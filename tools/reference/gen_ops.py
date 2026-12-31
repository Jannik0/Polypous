#!/usr/bin/env python3
"""Generates the op reference fixtures in fixtures/small/ops/ from PyTorch.

    python tools/reference/gen_ops.py            # regenerate fixtures/small/ops/
    python tools/reference/gen_ops.py --check    # fail if the committed fixtures differ

Layout and sidecar schema: docs/testing-strategy.md §3. Every case is declared in `CASES` below,
with its own fixed seed. Input data comes from NumPy's PCG64 (`Generator.random` and
`Generator.integers` are integer arithmetic, so they give the same values on every CPU and OS).
Outputs are computed with PyTorch on the CPU; matmul, pow and the transcendental ops are computed in
f64 and rounded once to the dtype under test, so the bytes don't depend on the BLAS or vectorized
kernel the CPU picks (see `ref_matmul` and `OpSpec.f64`). PyTorch's own result in the dtype under
test is checked against the tolerance. Ops with params (the `nn` ops) write them to the sidecar's
`params` key, after the inputs (`Case.params`, docs/testing-strategy.md §3.2). Every NaN of an
expected output is written as the canonical positive quiet NaN of its dtype (`canonical_nans`): the
NaN bits PyTorch produces depend on the vector kernel the CPU dispatches (#254). Inputs and params
keep the bits they are generated with.

The transformer ops and the model-scale matmul cases use op sidecar schema version 3
(docs/testing-strategy.md §3.11, `Case3`): expected values from graph-ir.md §3.4's reference functions
in f64, `scale_<output>` tensors for the sum-relative tolerance, `output_tolerances` for attention's
cache ports, and the generator's own checks. `--report` prints their measured values.

Needs the pinned versions from requirements.txt; `--check` refuses to compare otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import platform
import re
import sys
import tempfile
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixturelib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "ops")
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
GENERATOR = "tools/reference/gen_ops.py"
# The Python version the committed fixtures are generated with (docs/dev-environment.md). The
# tensors don't depend on it, but it is recorded in every sidecar.
PYTHON = "3.14"

try:
    import numpy as np
    import safetensors
    import safetensors.torch
    import torch
    import torch.nn.functional as F  # noqa: N812 - PyTorch's usual name, as in the spec's `F.`
except ImportError as e:  # pragma: no cover - depends on the environment
    np = safetensors = torch = F = None  # type: ignore[assignment]
    IMPORT_ERROR: ImportError | None = e
else:
    IMPORT_ERROR = None

# ---------------------------------------------------------------------------------------------
# Tolerances (docs/testing-strategy.md §2), written into every sidecar.

EXACT = {"exact": True, "atol": 0.0, "rtol": 0.0}
F32_ELEMENTWISE = {"exact": False, "atol": 1e-5, "rtol": 1e-4}
F32_MATMUL = {"exact": False, "atol": 1e-5, "rtol": 1e-3}
# f16/bf16: §2 gives rtol 1e-2 and no atol (also for outputs near zero, which every backend meets by
# computing f16/bf16 transcendentals in f32).
LOW_PRECISION = {"exact": False, "atol": 0.0, "rtol": 1e-2}


def elementwise_tol(dtype: str) -> dict[str, Any]:
    if dtype in ("i64", "i32", "bool"):
        return EXACT
    return F32_ELEMENTWISE if dtype == "f32" else LOW_PRECISION


def matmul_tol(dtype: str) -> dict[str, Any]:
    return F32_MATMUL if dtype == "f32" else LOW_PRECISION


# ---------------------------------------------------------------------------------------------
# Input data.


def torch_dtype(name: str) -> Any:
    return {
        "f32": torch.float32,
        "f16": torch.float16,
        "bf16": torch.bfloat16,
        "i64": torch.int64,
        "i32": torch.int32,
        "bool": torch.bool,
    }[name]


def uniform(rng: Any, shape: list[int], dtype: str, low: float = -2.0, high: float = 2.0) -> Any:
    """Uniform values in [low, high), drawn in f64 and rounded once to `dtype`."""
    values = rng.random(size=shape) * (high - low) + low
    return torch.from_numpy(values).to(torch_dtype(dtype))


def integers(rng: Any, shape: list[int], dtype: str, low: int, high: int) -> Any:
    values = rng.integers(low, high, size=shape, dtype=np.int64)
    return torch.from_numpy(values).to(torch_dtype(dtype))


def from_list(values: list[Any], dtype: str, shape: list[int] | None = None) -> Any:
    """A tensor from Python values, rounded once from f64 (floats) to `dtype`."""
    if dtype == "bool":
        t = torch.tensor(values, dtype=torch.bool)
    elif dtype in ("i64", "i32"):
        t = torch.tensor(values, dtype=torch.int64).to(torch_dtype(dtype))
    else:
        t = torch.tensor(values, dtype=torch.float64).to(torch_dtype(dtype))
    return t.reshape(shape) if shape is not None else t


# ---------------------------------------------------------------------------------------------
# Cases.


@dataclasses.dataclass(frozen=True)
class Case:
    op: str  # IR op name, docs/specs/graph-ir.md §3
    name: str
    description: str
    seed: int
    attributes: dict[str, Any]
    # Builds the named inputs, in order, from a seeded NumPy generator.
    inputs: Callable[[Any], list[tuple[str, Any]]]
    # Computes the reference outputs from the inputs, in order.
    reference: Callable[[list[Any]], list[tuple[str, Any]]]
    reference_text: str  # the PyTorch expression, for the sidecar
    tolerance: dict[str, Any]
    notes: str = ""
    # For references computed in f64 and rounded once: PyTorch's own result in the dtype under
    # test, which must meet the tolerance (checked by the generator, see `check_native`).
    native: Callable[[list[Any]], Any] | None = None
    # Ops with params (graph-ir.md §2.4): the names among `inputs`' tensors that are params, in
    # catalog order, written to the sidecar's `params` key (docs/testing-strategy.md §3.2). `None`
    # for ops without params (no key); `()` for an op with params whose optional ones are all left out.
    params: tuple[str, ...] | None = None


def ref_matmul(xs: list[Any]) -> list[tuple[str, Any]]:
    # f64, rounded once to the dtype under test: bit-reproducible on every CPU. A backend's f32
    # (or f16/bf16) accumulation differs by rounding only, which the tolerance covers.
    a, b = xs
    return [("out", torch.matmul(a.double(), b.double()).to(a.dtype))]


def check_native(case: Case, xs: list[Any], outs: list[tuple[str, Any]]) -> None:
    """PyTorch's own result in the dtype under test must meet the case's tolerance (NaN where the
    reference has NaN, the same inf where it has one)."""
    if case.native is None:
        return
    native = case.native(xs).double()
    expected = outs[0][1].double()
    tol = case.tolerance
    if not torch.allclose(native, expected, atol=tol["atol"], rtol=tol["rtol"], equal_nan=True):
        worst = (native - expected).abs().nan_to_num(0.0).max().item()
        raise SystemExit(f"{case.op}/{case.name}: native torch misses the tolerance (max abs err {worst})")


MATMUL_NOTES = (
    "out is torch.matmul in f64, rounded once to the dtype under test, so the bytes don't depend on "
    "the CPU's BLAS kernel; torch.matmul in the dtype itself meets the tolerance (checked by the generator)."
)


def matmul_lhs(rng: Any, name: str, shape: list[int], dtype: str) -> Any:
    """`a` of a matmul case: uniform in [-2, 2), as the view the name asks for (see LAYOUTS)."""
    layout = layout_of(name)
    return uniform(rng, shape, dtype) if layout is None else layout_input(rng, shape, dtype, layout)


def matmul_case(name: str, seed: int, dtype: str, lhs: list[int], rhs: list[int], description: str) -> Case:
    return Case(
        op="core.matmul",
        name=name,
        description=description,
        seed=seed,
        attributes={},
        inputs=lambda rng: [("a", matmul_lhs(rng, name, lhs, dtype)), ("b", uniform(rng, rhs, dtype))],
        reference=ref_matmul,
        reference_text="torch.matmul(a.double(), b.double()).to(a.dtype)",
        tolerance=matmul_tol(dtype),
        notes=(LAYOUT_NOTES[layout_of(name)].replace("x is", "a is") + " " + MATMUL_NOTES) if layout_of(name) else MATMUL_NOTES,
        native=lambda xs: torch.matmul(xs[0], xs[1]),
    )


def reshape_case(name: str, seed: int, dtype: str, shape: list[int], new_shape: list[int]) -> Case:
    def inputs(rng: Any) -> list[tuple[str, Any]]:
        if dtype == "bool":
            return [("x", torch.from_numpy(rng.integers(0, 2, size=shape, dtype=np.int64)).to(torch.bool))]
        if dtype in ("i64", "i32"):
            return [("x", integers(rng, shape, dtype, -1000, 1000))]
        return [("x", uniform(rng, shape, dtype))]

    return Case(
        op="core.reshape",
        name=name,
        description=f"{dtype} {shape} -> {new_shape}, row-major order kept.",
        seed=seed,
        attributes={"shape": new_shape},
        inputs=inputs,
        reference=lambda xs: [("out", torch.reshape(xs[0], new_shape))],
        reference_text="torch.reshape(x, shape)",
        tolerance=EXACT,
    )


# Subnormal numbers are deliberately left out of every fixture: a device may flush subnormal inputs
# and results to zero (graph-ir.md §3.1.8; the Vulkan drivers of the reference machine do), so
# results that involve them are backend-defined. The harness can't tell which devices keep
# subnormals, so a subnormal case would fail by design on a valid device. The smallest normal
# numbers test the "tiny but non-zero" edge instead. `write_case` refuses subnormal values, and
# tools/ci/check_fixtures.py checks the committed files (fixturelib.subnormal_problems).
F32_MIN_NORMAL = 2.0**-126  # 1.1754944e-38, also the smallest normal bf16
F16_MIN_NORMAL = 2.0**-14  # 6.1035156e-05

# Cast inputs. Values are rounded once to the source dtype; per target, values whose result is not
# pinned down by PyTorch's documented semantics are left out (see `cast_values`).
CAST_FLOAT_VALUES = [
    0.0, -0.0, 1.0, -1.0, 0.5, -2.75, 1.0 / 3.0, -0.1,
    1.00390625,  # 1 + 2^-8: bf16 tie, rounds to even (1.0)
    1.01171875,  # 1 + 3·2^-8: bf16 tie, rounds to even (1.015625)
    1.00048828125,  # 1 + 2^-11: f16 tie, rounds to even (1.0)
    2049.0,  # f16 rounds to 2048
    65504.0,  # largest f16
    65520.0,  # rounds to inf in f16
    1e5, -1e5,  # inf in f16
    F16_MIN_NORMAL,  # smallest normal f16 (2^-14); exact in every float dtype
    1e-30,  # underflows to 0 in f16, normal in bf16
    3.0e38,  # finite in f32 and bf16
    float("inf"), float("-inf"), float("nan"),
    123456.789, -7.5,
]
CAST_FLOAT_TO_INT_VALUES = [
    0.0, -0.0, 0.4, -0.4, 0.99, -0.99, 1.0, -1.5, 2.5, -2.5, 7.9, -7.9,
    100.25, -100.75, 1000.0, -1024.5, 65504.0, -65504.0, 123456.7, -2147483648.0, 2147483520.0,
]
CAST_INT_VALUES = [
    0, 1, -1, 2, -7, 127, -128, 255, 256, 257, 2049, -2049, 65504, -65504,
    16777217, -16777217, 2147483647, -2147483648,
]
CAST_I64_ONLY_VALUES = [2**40 + 3, -(2**53) - 1]
CAST_BOOL_VALUES = [True, False, True, True, False, False]
DTYPE_NAMES = ["f32", "f16", "bf16", "i64", "i32", "bool"]
FLOATS = ("f32", "f16", "bf16")
INTS = ("i64", "i32")


def cast_values(src: str, dst: str) -> tuple[Any, str]:
    """The input tensor for a cast case, and the sidecar note on what was left out and why."""
    if src == "bool":
        return from_list(CAST_BOOL_VALUES, "bool", [2, 3]), ""
    if src in FLOATS and dst in INTS:
        x = from_list(CAST_FLOAT_TO_INT_VALUES, src)
        # Only values that are finite and in i32 range after rounding to the source dtype.
        x64 = x.double()
        x = x[(x64 >= -(2.0**31)) & (x64 < 2.0**31)]
        return x, (
            "Float to int truncates toward zero. Inputs are finite, not NaN and inside the i32 range "
            "after rounding to the source dtype; out-of-range and NaN conversions are undefined in PyTorch."
        )
    if src in FLOATS:
        note = "Includes ±0.0, ±inf, NaN, the smallest normal f16, f16/bf16 rounding ties and overflow to inf (no subnormals: backend-defined, graph-ir.md §3.1.8)."
        if dst == "bool":
            note += " Non-zero is true, NaN is true, -0.0 is false."
        if dst in FLOATS and dst != src:
            note += " NaN payloads are not part of the semantics: any NaN matches any NaN."
        return from_list(CAST_FLOAT_VALUES, src), note
    # Integer source.
    values = CAST_INT_VALUES + (CAST_I64_ONLY_VALUES if src == "i64" and dst in ("i64", "f32", "bool") else [])
    note = "Int to float rounds to nearest, ties to even."
    if dst in ("f16", "bf16"):
        # PyTorch converts through f32 first; keep |v| < 2^24 so that step is exact and there is
        # one rounding. f16 also drops values above its range (overflow to inf).
        values = [v for v in values if abs(v) < 2**24 and (dst != "f16" or abs(v) <= 65504)]
        note += " Values are below 2^24 (no double rounding through f32)"
        note += " and inside the f16 range." if dst == "f16" else "."
    if src == "i64" and dst == "i32":
        note = "Values are inside the i32 range; narrowing out-of-range integers is not tested."
    if dst == "bool":
        note = "Non-zero is true."
    if dst == src:
        note = "Cast to the same dtype is the identity."
    return from_list(values, src), note


def cast_case(src: str, dst: str, seed: int) -> Case:
    x, note = cast_values(src, dst)
    return Case(
        op="core.cast",
        name=f"{src}_to_{dst}",
        description=f"Tensor.to({dst}) from {src}.",
        seed=seed,
        attributes={"dtype": dst},
        inputs=lambda rng: [("x", x)],
        reference=lambda xs: [("out", xs[0].to(torch_dtype(dst)))],
        reference_text=f"x.to({dst})",
        tolerance=EXACT,
        notes=note,
    )


# ---------------------------------------------------------------------------------------------
# Shape, indexing and creation ops (docs/specs/graph-ir.md §3.2 "Shape", "Indexing", "Creation").
# All exact: they move or create values, they don't compute new ones. Attributes are written as a
# graph would write them (negative axes, `-1`, negative `slice` bounds, defaults left out); the
# Rust tests normalize them like the IR analysis does.
#
# Non-contiguous inputs: a case whose name starts with `permuted_`, `transposed_`, `expanded_` or
# `strided_` builds its first input as that PyTorch view (`layout_input`), computes the reference on
# the view, and stores the logical values. The Rust harness feeds the same kind of view on the device
# (`feed_layout` in crates/polypous-backend/tests/reference/common.rs), so layout bugs show up.

LAYOUTS = ("permuted", "transposed", "expanded", "strided")
LAYOUT_NOTES = {
    "permuted": "x is fed as a permuted view: uploaded with its dims reversed, then permuted back.",
    "transposed": "x is fed as a transposed view: uploaded with its last two dims swapped, then transposed back.",
    "expanded": "x is fed as an expanded view (stride 0 along dim 0): its rows along dim 0 are equal.",
    "strided": "x is fed as a stepped slice view (every second row along dim 0, from row 1).",
}


def layout_of(name: str) -> str | None:
    return next((layout for layout in LAYOUTS if name.startswith(layout + "_")), None)


def rand(rng: Any, shape: list[int], dtype: str) -> Any:
    """Random values of `dtype`: uniform floats in [-2, 2), integers in [-1000, 1000), random bools."""
    if dtype == "bool":
        return torch.from_numpy(rng.integers(0, 2, size=shape, dtype=np.int64)).to(torch.bool)
    if dtype in INTS:
        return integers(rng, shape, dtype, -1000, 1000)
    return uniform(rng, shape, dtype)


def layout_input(rng: Any, shape: list[int], dtype: str, layout: str | None) -> Any:
    """A tensor of `shape`, as the PyTorch view `layout` names (see LAYOUTS above)."""
    if layout is None:
        return rand(rng, shape, dtype)
    if layout == "permuted":
        rev = list(reversed(range(len(shape))))
        x = rand(rng, [shape[i] for i in rev], dtype).permute(rev)
    elif layout == "transposed":
        x = rand(rng, shape[:-2] + [shape[-1], shape[-2]], dtype).transpose(-2, -1)
    elif layout == "expanded":
        x = rand(rng, [1] + shape[1:], dtype).expand(shape)
    else:
        x = rand(rng, [2 * shape[0]] + shape[1:], dtype)[1::2]
    assert not x.is_contiguous(), f"{layout} {shape}: not a non-contiguous view"
    return x


def exact_case(
    op: str,
    name: str,
    seed: int,
    description: str,
    inputs: Callable[[Any], list[tuple[str, Any]]],
    fn: Callable[[list[Any]], Any],
    reference_text: str,
    attributes: dict[str, Any],
    notes: str = "",
) -> Case:
    """A case whose reference is `fn(inputs)`: one tensor (`out`) or a list (`out0`, `out1`, …)."""

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        out = fn(xs)
        if isinstance(out, (list, tuple)):
            return [(f"out{i}", t) for i, t in enumerate(out)]
        return [("out", out)]

    layout = layout_of(name)
    if layout is not None:
        notes = (LAYOUT_NOTES[layout] + " " + notes).strip()
    return Case(op=op, name=name, description=description, seed=seed, attributes=attributes, inputs=inputs,
                reference=reference, reference_text=reference_text, tolerance=EXACT, notes=notes)


def x_case(op: str, name: str, seed: int, dtype: str, shape: list[int], attributes: dict[str, Any],
           fn: Callable[[Any], Any], text: str, description: str, notes: str = "") -> Case:
    """A one-input shape op case: x of `dtype` and `shape` (as the view the name asks for)."""
    layout = layout_of(name)
    return exact_case(op, name, seed, f"{dtype} {shape}: {description}",
                      lambda rng: [("x", layout_input(rng, shape, dtype, layout))],
                      lambda xs: fn(xs[0]), text, attributes, notes)


def as_rank1(t: Any) -> Any:
    """PyTorch's 0-dim results are shape [1] here (graph-ir.md §3.1.5)."""
    return t.reshape(1) if t.dim() == 0 else t


def shape_cases() -> list[Case]:
    cases = [
        reshape_case("3d_to_2d_f32", 301, "f32", [2, 3, 4], [4, 6]),
        reshape_case("1d_to_6d_f32", 302, "f32", [24], [2, 1, 3, 1, 2, 2]),
        reshape_case("2d_to_3d_bf16", 303, "bf16", [4, 6], [2, 2, 6]),
        reshape_case("1d_to_2d_i64", 304, "i64", [12], [3, 4]),
        reshape_case("2d_to_3d_bool", 305, "bool", [2, 6], [3, 2, 2]),
    ]

    def reshape(name: str, seed: int, dtype: str, shape: list[int], target: list[int], description: str) -> Case:
        return x_case("core.reshape", name, seed, dtype, shape, {"shape": target},
                      lambda x: torch.reshape(x, target), "torch.reshape(x, shape)", description)

    cases += [
        reshape("minus_one_f16", 306, "f16", [3, 4], [2, -1], "-> [2, -1]: -1 stands for 6."),
        reshape("rank6_to_1d_i32", 307, "i32", [1, 2, 1, 3, 1, 2], [-1], "rank 6 -> [-1]."),
        reshape("permuted_f32", 308, "f32", [2, 3, 4], [4, -1], "permute, then reshape to [4, -1]."),
        reshape("transposed_f16", 309, "f16", [3, 4], [12], "transpose, then reshape to [12]."),
        reshape("expanded_i32", 310, "i32", [3, 2, 2], [2, 6], "expand, then reshape to [2, 6]."),
        reshape("strided_bool", 311, "bool", [4, 3], [3, 4], "a stepped slice, then reshape to [3, 4]."),
    ]

    def flatten(name: str, seed: int, dtype: str, shape: list[int], start: int | None, end: int | None,
                description: str) -> Case:
        attrs = {k: v for k, v in (("start_dim", start), ("end_dim", end)) if v is not None}
        s, e = (0 if start is None else start), (-1 if end is None else end)
        return x_case("core.flatten", name, seed, dtype, shape, attrs, lambda x: torch.flatten(x, s, e),
                      "torch.flatten(x, start_dim, end_dim)", description)

    cases += [
        flatten("default_f32", 901, "f32", [2, 3, 4], None, None, "defaults: everything into one dim."),
        flatten("middle_f16", 902, "f16", [2, 3, 4, 5], 1, 2, "dims 1..2."),
        flatten("negative_dims_bf16", 903, "bf16", [2, 3, 4, 5], -3, -2, "dims -3..-2."),
        flatten("size1_i64", 904, "i64", [1, 1, 3], 0, 1, "two size-1 dims."),
        flatten("rank6_i32", 905, "i32", [2, 1, 2, 1, 2, 2], 2, None, "rank 6, dims 2..-1."),
        flatten("single_dim_bool", 906, "bool", [3, 4], 1, 1, "start_dim = end_dim: unchanged."),
        flatten("rank1_f32", 907, "f32", [5], None, None, "rank 1: unchanged."),
        flatten("permuted_f32", 908, "f32", [2, 3, 4], 0, 1, "permute, then flatten dims 0..1."),
        flatten("strided_i64", 909, "i64", [3, 2, 2], 1, 2, "a stepped slice, then flatten dims 1..2."),
    ]

    def permute(name: str, seed: int, dtype: str, shape: list[int], dims: list[int], description: str) -> Case:
        return x_case("core.permute", name, seed, dtype, shape, {"dims": dims}, lambda x: torch.permute(x, dims),
                      "torch.permute(x, dims)", description)

    cases += [
        permute("rank3_f32", 911, "f32", [2, 3, 4], [2, 0, 1], "dims [2, 0, 1]."),
        permute("negative_f16", 912, "f16", [2, 3, 4], [-1, 0, -2], "negative dims [-1, 0, -2]."),
        permute("rank6_bf16", 913, "bf16", [1, 2, 3, 1, 2, 2], [5, 3, 1, 0, 2, 4], "rank 6."),
        permute("identity_i64", 914, "i64", [3, 4], [0, 1], "the identity."),
        permute("rank2_i32", 915, "i32", [3, 4], [1, 0], "a transpose."),
        permute("rank4_bool", 916, "bool", [2, 3, 1, 2], [3, 1, 2, 0], "rank 4 with a size-1 dim."),
        permute("rank1_f32", 917, "f32", [5], [0], "rank 1."),
        permute("transposed_f32", 918, "f32", [3, 4, 5], [2, 1, 0], "transpose, then permute [2, 1, 0]."),
        permute("expanded_i64", 919, "i64", [3, 2, 4], [1, 2, 0], "expand, then permute [1, 2, 0]."),
    ]

    def transpose(name: str, seed: int, dtype: str, shape: list[int], d0: int, d1: int, description: str) -> Case:
        return x_case("core.transpose", name, seed, dtype, shape, {"dim0": d0, "dim1": d1},
                      lambda x: torch.transpose(x, d0, d1), "torch.transpose(x, dim0, dim1)", description)

    cases += [
        transpose("last_two_f32", 921, "f32", [2, 3, 4], 1, 2, "dims 1 and 2."),
        transpose("negative_f16", 922, "f16", [2, 3, 4], -1, 0, "dims -1 and 0."),
        transpose("same_dim_bf16", 923, "bf16", [3, 4], 1, 1, "the same dim twice: unchanged."),
        transpose("rank6_i64", 924, "i64", [2, 1, 3, 1, 2, 2], 0, 5, "rank 6, dims 0 and 5."),
        transpose("rank2_i32", 925, "i32", [4, 3], 0, 1, "rank 2."),
        transpose("rank3_bool", 926, "bool", [2, 3, 4], 0, 2, "dims 0 and 2."),
        transpose("permuted_f32", 927, "f32", [2, 3, 4], 0, 1, "permute, then transpose dims 0 and 1."),
        transpose("expanded_i32", 928, "i32", [3, 4], 0, 1, "expand, then transpose."),
    ]

    def squeeze(name: str, seed: int, dtype: str, shape: list[int], dims: list[int] | None, description: str) -> Case:
        attrs = {} if dims is None else {"dim": dims}
        fn = (lambda x: as_rank1(torch.squeeze(x))) if dims is None else (lambda x: as_rank1(torch.squeeze(x, tuple(dims))))
        return x_case("core.squeeze", name, seed, dtype, shape, attrs, fn, "torch.squeeze(x, dim)", description,
                      "PyTorch's 0-dim result is shape [1] here (graph-ir.md §3.1.5)." if all(d == 1 for d in shape) else "")

    cases += [
        squeeze("all_size1_f32", 931, "f32", [1, 3, 1, 4], None, "no dim: every size-1 dim removed."),
        squeeze("listed_f16", 932, "f16", [1, 3, 1, 4], [2], "dim [2] only."),
        squeeze("negative_bf16", 933, "bf16", [2, 1, 3, 1], [-1, 1], "dims [-1, 1]."),
        squeeze("to_scalar_i64", 934, "i64", [1, 1, 1], None, "every dim removed: the result is [1]."),
        squeeze("rank1_to_scalar_i32", 935, "i32", [1], [0], "squeeze [1] at dim 0: stays [1]."),
        squeeze("rank6_bool", 936, "bool", [1, 2, 1, 3, 1, 2], None, "rank 6, no dim."),
        squeeze("no_size1_f32", 937, "f32", [2, 3], None, "no size-1 dim: unchanged."),
        squeeze("permuted_f32", 938, "f32", [1, 3, 1, 4], None, "permute, then squeeze."),
        squeeze("expanded_i32", 939, "i32", [2, 1, 3], [1], "expand, then squeeze dim 1."),
    ]

    def unsqueeze(name: str, seed: int, dtype: str, shape: list[int], dim: int, description: str) -> Case:
        return x_case("core.unsqueeze", name, seed, dtype, shape, {"dim": dim}, lambda x: torch.unsqueeze(x, dim),
                      "torch.unsqueeze(x, dim)", description)

    cases += [
        unsqueeze("front_f32", 941, "f32", [3, 4], 0, "dim 0."),
        unsqueeze("middle_f16", 942, "f16", [3, 4], 1, "dim 1."),
        unsqueeze("end_bf16", 943, "bf16", [3, 4], 2, "dim 2 (= rank): a trailing 1."),
        unsqueeze("negative_i64", 944, "i64", [3, 4], -1, "dim -1: a trailing 1."),
        unsqueeze("negative_first_i32", 945, "i32", [3, 4], -3, "dim -3: a leading 1."),
        unsqueeze("rank5_to_6_bool", 946, "bool", [2, 1, 2, 1, 2], 3, "rank 5 to rank 6."),
        unsqueeze("rank1_f32", 947, "f32", [5], 0, "rank 1."),
        unsqueeze("transposed_f32", 948, "f32", [3, 4], 1, "transpose, then unsqueeze dim 1."),
    ]

    def expand(name: str, seed: int, dtype: str, shape: list[int], target: list[int], description: str) -> Case:
        return x_case("core.expand", name, seed, dtype, shape, {"shape": target}, lambda x: x.expand(target),
                      "x.expand(shape)", description)

    cases += [
        expand("size1_f32", 951, "f32", [3, 1], [3, 4], "-> [3, 4]."),
        expand("new_leading_f16", 952, "f16", [3], [2, 3], "-> [2, 3]: a new leading dim."),
        expand("minus_one_bf16", 953, "bf16", [1, 4], [3, -1], "-> [3, -1]: -1 keeps 4."),
        expand("rank6_i64", 954, "i64", [1, 2, 1], [2, 2, 2, 3, 2, 2], "-> rank 6."),
        expand("same_i32", 955, "i32", [2, 3], [2, 3], "-> the same shape."),
        expand("leading_bool", 956, "bool", [1, 3], [2, 4, 3], "-> [2, 4, 3]."),
        expand("expanded_f32", 957, "f32", [3, 1], [2, 3, 5], "expand, then expand again."),
        expand("transposed_i32", 958, "i32", [1, 3, 2], [4, 3, 2], "transpose, then expand."),
    ]

    def concat(name: str, seed: int, dtype: str, shapes: list[list[int]], dim: int, description: str) -> Case:
        layout = layout_of(name)

        def inputs(rng: Any) -> list[tuple[str, Any]]:
            return [(f"xs{i}", layout_input(rng, s, dtype, layout if i == 0 else None)) for i, s in enumerate(shapes)]

        return exact_case("core.concat", name, seed, f"{dtype} {shapes} along dim {dim}: {description}", inputs,
                          lambda xs: torch.cat(xs, dim), "torch.cat(xs, dim)", {"dim": dim})

    cases += [
        concat("two_f32", 961, "f32", [[2, 3], [2, 4]], 1, "two inputs."),
        concat("one_input_f16", 962, "f16", [[2, 3]], 0, "a single input."),
        concat("many_bf16", 963, "bf16", [[1, 3], [2, 3], [1, 3], [3, 3], [1, 3]], 0, "five inputs."),
        concat("negative_i64", 964, "i64", [[2, 2, 1], [2, 2, 3]], -1, "dim -1."),
        concat("rows_i32", 965, "i32", [[2, 3], [1, 3]], 0, "dim 0."),
        concat("three_bool", 966, "bool", [[2, 1, 2], [2, 2, 2], [2, 3, 2]], 1, "three inputs."),
        concat("rank6_f32", 967, "f32", [[1, 2, 1, 2, 1, 2], [1, 2, 1, 1, 1, 2]], 3, "rank 6."),
        concat("rank1_f32", 968, "f32", [[3], [2]], 0, "rank 1."),
        concat("expanded_f32", 969, "f32", [[3, 4], [2, 4]], 0, "expand, then concat."),
        concat("permuted_i32", 970, "i32", [[2, 3, 2], [2, 3, 1]], 2, "permute, then concat."),
        concat("strided_bool", 971, "bool", [[2, 3], [2, 2]], 1, "a stepped slice, then concat."),
    ]

    def split(name: str, seed: int, dtype: str, shape: list[int], dim: int, sizes: list[int], description: str) -> Case:
        return x_case("core.split", name, seed, dtype, shape, {"dim": dim, "sizes": sizes},
                      lambda x: list(torch.split(x, sizes, dim)), "torch.split(x, sizes, dim)", description)

    cases += [
        split("even_f32", 981, "f32", [6, 2], 0, [2, 2, 2], "even sizes."),
        split("uneven_f16", 982, "f16", [2, 7], 1, [1, 4, 2], "uneven sizes."),
        split("single_bf16", 983, "bf16", [3, 4], 0, [3], "one piece: the whole tensor."),
        split("negative_i64", 984, "i64", [2, 3, 5], -1, [2, 3], "dim -1."),
        split("rank1_i32", 985, "i32", [5], 0, [1, 1, 3], "rank 1."),
        split("uneven_bool", 986, "bool", [2, 4], 1, [3, 1], "uneven sizes."),
        split("rank6_f32", 987, "f32", [1, 2, 1, 2, 1, 5], 5, [4, 1], "rank 6."),
        split("transposed_f32", 988, "f32", [4, 6], 1, [1, 5], "transpose, then split."),
        split("strided_i64", 989, "i64", [4, 3], 0, [3, 1], "a stepped slice, then split."),
    ]

    def slice_(name: str, seed: int, dtype: str, shape: list[int], dim: int, start: int | None, end: int | None,
               step: int | None, description: str) -> Case:
        attrs = {"dim": dim} | {k: v for k, v in (("start", start), ("end", end), ("step", step)) if v is not None}
        sl = slice(start, end, step)
        return x_case("core.slice", name, seed, dtype, shape, attrs, lambda x: x[(slice(None),) * (dim % len(shape)) + (sl,)],
                      "x[(slice(None),) * dim + (slice(start, end, step),)]", description)

    cases += [
        slice_("basic_f32", 991, "f32", [5, 4], 0, 1, 4, None, "rows 1..4."),
        slice_("step2_f16", 992, "f16", [3, 9], 1, 0, 9, 2, "step 2."),
        slice_("step3_no_end_bf16", 993, "bf16", [10], 0, 1, None, 3, "from 1, step 3, no end."),
        slice_("negative_bounds_i64", 994, "i64", [4, 8], 1, -5, -1, None, "start -5, end -1."),
        slice_("negative_start_step2_i32", 995, "i32", [7], 0, -7, 7, 2, "start -7 (= -n), step 2."),
        slice_("end_clamped_f32", 996, "f32", [3, 5], 1, 2, 100, None, "end 100 is clamped to 5."),
        slice_("step2_bool", 997, "bool", [3, 4], 0, 1, None, 2, "from 1, step 2."),
        slice_("rank6_f32", 998, "f32", [2, 1, 2, 1, 6, 2], 4, -4, None, 3, "rank 6, dim 4, start -4, step 3."),
        slice_("single_element_f32", 999, "f32", [5], 0, 3, 4, None, "one element."),
        slice_("step_beyond_f32", 1000, "f32", [5, 2], 0, 1, None, 10, "a step past the end: one row."),
        slice_("negative_dim_f16", 1001, "f16", [2, 6], -1, None, -2, None, "dim -1, end -2."),
        slice_("transposed_f32", 1002, "f32", [4, 6], 1, 1, 5, 2, "transpose, then slice with step 2."),
        slice_("strided_i32", 1003, "i32", [6, 3], 0, 1, None, 2, "a stepped slice of a stepped slice."),
        slice_("expanded_bool", 1004, "bool", [4, 3], 0, 1, 3, None, "expand, then slice."),
    ]

    def pad(name: str, seed: int, dtype: str, shape: list[int], widths: list[int], value: Any, description: str) -> Case:
        attrs: dict[str, Any] = {"pad": widths}
        if value is not None:
            attrs["value"] = value
        v = {"nan": NAN, "inf": INF, "-inf": -INF}.get(value, value) if isinstance(value, str) else value
        fn = (lambda x: F.pad(x, widths, "constant")) if value is None else (lambda x: F.pad(x, widths, "constant", v))
        return x_case("core.pad", name, seed, dtype, shape, attrs, fn, "F.pad(x, pad, mode, value)", description)

    cases += [
        pad("last_dim_f32", 1011, "f32", [2, 3], [1, 2], None, "pad [1, 2], default value 0."),
        pad("two_dims_f16", 1012, "f16", [2, 3], [1, 0, 0, 2], 1.5, "pad [1, 0, 0, 2], value 1.5."),
        pad("zero_widths_bf16", 1013, "bf16", [2, 3, 4], [0, 0, 1, 1, 0, 0], -2.0, "only the middle dim padded, value -2."),
        pad("all_dims_i64", 1014, "i64", [2, 3], [1, 1, 2, 0], 7, "both dims, value 7."),
        pad("rank1_i32", 1015, "i32", [3], [2, 3], -5, "rank 1, value -5."),
        pad("default_bool", 1016, "bool", [2, 2], [1, 1], None, "default value: false."),
        pad("true_bool", 1017, "bool", [2, 3], [0, 1, 1, 0], True, "value true."),
        pad("nan_f32", 1018, "f32", [2, 2], [1, 1], "nan", "value NaN."),
        pad("neg_inf_f32", 1019, "f32", [3], [0, 2], "-inf", "value -inf."),
        pad("int_value_f32", 1020, "f32", [2, 2], [1, 0], 3, "an integer value for a float tensor."),
        pad("rank6_f32", 1021, "f32", [1, 2, 1, 2, 1, 2], [1, 0, 0, 1, 2, 1], 0.5, "rank 6, the last three dims."),
        pad("no_op_i64", 1022, "i64", [2, 3], [0, 0], 9, "zero widths: unchanged."),
        pad("permuted_f32", 1023, "f32", [2, 3, 4], [1, 1, 0, 1], -1.0, "permute, then pad."),
        pad("expanded_i32", 1024, "i32", [3, 2], [1, 0, 1, 1], 4, "expand, then pad."),
        pad("strided_bool", 1025, "bool", [2, 3], [1, 1], True, "a stepped slice, then pad."),
    ]
    return cases


def indexing_cases() -> list[Case]:
    cases = []

    def gather(name: str, seed: int, dtype: str, idx_dtype: str, shape: list[int], index_shape: list[int], dim: int,
               description: str) -> Case:
        layout = layout_of(name)
        size = shape[dim]

        def inputs(rng: Any) -> list[tuple[str, Any]]:
            x = layout_input(rng, shape, dtype, layout)
            return [("x", x), ("index", integers(rng, index_shape, idx_dtype, 0, size))]

        return exact_case("core.gather", name, seed,
                          f"x {dtype} {shape}, index {idx_dtype} {index_shape}, dim {dim}: {description}",
                          inputs, lambda xs: torch.gather(xs[0], dim, xs[1]), "torch.gather(x, dim, index)", {"dim": dim})

    cases += [
        gather("axis0_f32_i64", 1101, "f32", "i64", [3, 4], [5, 4], 0, "dim 0, repeated indices."),
        gather("axis1_f32_i32", 1102, "f32", "i32", [3, 4], [3, 6], 1, "dim 1, i32 indices."),
        gather("rank3_axis0_f16_i64", 1103, "f16", "i64", [3, 2, 4], [2, 2, 4], 0, "rank 3, dim 0."),
        gather("rank3_axis1_bf16_i32", 1104, "bf16", "i32", [3, 2, 4], [3, 5, 4], 1, "rank 3, dim 1."),
        gather("rank3_axis2_i64_i64", 1105, "i64", "i64", [3, 2, 4], [3, 2, 3], 2, "rank 3, dim 2."),
        gather("negative_dim_i32_i32", 1106, "i32", "i32", [2, 5], [2, 3], -1, "dim -1."),
        gather("smaller_index_f32_i64", 1107, "f32", "i64", [4, 5, 3], [2, 6, 2], 1,
               "index smaller than x outside dim (PyTorch reads the leading part)."),
        gather("bool_i64", 1108, "bool", "i64", [3, 4], [3, 4], 1, "bool x."),
        gather("bool_i32", 1109, "bool", "i32", [3, 4], [2, 4], 0, "bool x, i32 indices."),
        gather("rank1_f32_i64", 1110, "f32", "i64", [5], [8], 0, "rank 1, more indices than elements."),
        gather("rank6_f32_i32", 1111, "f32", "i32", [2, 1, 3, 2, 1, 2], [2, 1, 4, 2, 1, 2], 2, "rank 6, dim 2."),
        gather("rank6_axis5_i64_i64", 1112, "i64", "i64", [1, 2, 1, 2, 1, 3], [1, 2, 1, 2, 1, 2], 5, "rank 6, dim 5."),
        gather("permuted_f32_i64", 1113, "f32", "i64", [3, 4, 2], [3, 4, 2], 1, "permute, then gather."),
        gather("transposed_f16_i32", 1114, "f16", "i32", [4, 3], [2, 3], 0, "transpose, then gather."),
        gather("expanded_i32_i64", 1115, "i32", "i64", [3, 4], [3, 2], 1, "expand, then gather."),
        gather("strided_bool_i32", 1116, "bool", "i32", [3, 4], [3, 4], 1, "a stepped slice, then gather."),
    ]

    def index_select(name: str, seed: int, dtype: str, idx_dtype: str, shape: list[int], n: int, dim: int,
                     description: str) -> Case:
        layout = layout_of(name)
        size = shape[dim]

        def inputs(rng: Any) -> list[tuple[str, Any]]:
            x = layout_input(rng, shape, dtype, layout)
            return [("x", x), ("index", integers(rng, [n], idx_dtype, 0, size))]

        return exact_case("core.index_select", name, seed,
                          f"x {dtype} {shape}, {n} {idx_dtype} indices, dim {dim}: {description}",
                          inputs, lambda xs: torch.index_select(xs[0], dim, xs[1]), "torch.index_select(x, dim, index)",
                          {"dim": dim})

    cases += [
        index_select("axis0_f32_i64", 1121, "f32", "i64", [4, 3], 6, 0, "dim 0, repeated indices."),
        index_select("axis1_f16_i32", 1122, "f16", "i32", [3, 5], 2, 1, "dim 1, i32 indices."),
        index_select("negative_dim_bf16_i64", 1123, "bf16", "i64", [2, 4], 4, -1, "dim -1."),
        index_select("rank3_axis0_i64_i32", 1124, "i64", "i32", [3, 2, 4], 1, 0, "rank 3, dim 0, one index."),
        index_select("rank3_axis1_i32_i64", 1125, "i32", "i64", [3, 2, 4], 3, 1, "rank 3, dim 1."),
        index_select("rank3_axis2_bool_i32", 1126, "bool", "i32", [3, 2, 4], 5, 2, "rank 3, dim 2."),
        index_select("rank1_f32_i64", 1127, "f32", "i64", [5], 7, 0, "rank 1."),
        index_select("rank6_f32_i32", 1128, "f32", "i32", [1, 2, 1, 2, 1, 3], 4, 5, "rank 6, dim 5."),
        index_select("bool_i64", 1129, "bool", "i64", [4, 2], 3, 0, "bool x."),
        index_select("transposed_f32_i32", 1130, "f32", "i32", [3, 4], 3, 1, "transpose, then index_select."),
        index_select("expanded_i64_i64", 1131, "i64", "i64", [3, 4], 2, 0, "expand, then index_select."),
        index_select("permuted_bf16_i64", 1132, "bf16", "i64", [2, 3, 4], 3, 2, "permute, then index_select."),
    ]
    return cases


def attr_float(v: Any) -> Any:
    """A `scalar` attribute value as PyTorch takes it (§3.1.7 strings for NaN and infinities)."""
    return {"nan": NAN, "inf": INF, "-inf": -INF}.get(v, v) if isinstance(v, str) else v


F16_DOUBLE_ROUNDING = 1.0 + 2.0**-11 + 2.0**-40  # rounds to 1.0 through f32 (PyTorch), up from f64 directly
BF16_DOUBLE_ROUNDING = 1.0 + 2.0**-8 + 2.0**-40
ROUNDING_NOTES = (
    "Float values are rounded from f64 to f32 and then to f16/bf16, as PyTorch does: "
    f"{F16_DOUBLE_ROUNDING!r} gives 1.0 in f16 (one rounding from f64 would give 1.0009765625)."
)


def creation_cases() -> list[Case]:
    cases = []

    def constant(name: str, seed: int, dtype: str, shape: list[int], values: list[Any], description: str,
                 notes: str = "") -> Case:
        def fn(xs: list[Any]) -> Any:
            return torch.tensor([attr_float(v) for v in values], dtype=torch_dtype(dtype)).reshape(shape)

        return exact_case("core.constant", name, seed, f"{dtype} {shape}: {description}", lambda rng: [], fn,
                          "torch.tensor(values, dtype=dtype).reshape(shape)",
                          {"dtype": dtype, "shape": shape, "values": values}, notes)

    cases += [
        constant("f32", 1201, "f32", [2, 4], [0.1, -2.5, 3, 1e30, "inf", "-inf", "nan", -0.0],
                 "rounding, an integer value, overflow-free large values, ±inf, NaN, -0.0."),
        constant("f16", 1202, "f16", [2, 3], [0.1, 65504.0, 1e5, F16_DOUBLE_ROUNDING, -7, F16_MIN_NORMAL],
                 "rounding, the largest f16, overflow to inf, double rounding, the smallest normal f16.",
                 ROUNDING_NOTES + " A finite value beyond the dtype's range rounds to inf (IEEE 754), as in torch.tensor; "
                 "torch.full and F.pad raise for it instead, so only this op has a fixture for it."),
        constant("bf16", 1203, "bf16", [3], [0.1, BF16_DOUBLE_ROUNDING, 3e38], "rounding, double rounding, large values.",
                 ROUNDING_NOTES),
        constant("i64", 1204, "i64", [4], [I64_MIN, I64_MAX, 0, -(2**53) - 1], "the i64 limits, beyond 2^53."),
        constant("i32", 1205, "i32", [2, 2], [I32_MIN, I32_MAX, -1, 7], "the i32 limits."),
        constant("bool", 1206, "bool", [3], [True, False, True], "true and false."),
        constant("scalar_f32", 1207, "f32", [1], [2.5], "a scalar."),
        constant("rank6_i32", 1208, "i32", [1, 2, 1, 2, 1, 2], list(range(-4, 4)), "rank 6."),
    ]

    def arange(name: str, seed: int, start: int | None, end: int, step: int | None, dtype: str | None,
               description: str) -> Case:
        attrs = {k: v for k, v in (("start", start), ("end", end), ("step", step), ("dtype", dtype)) if v is not None}
        s, st, dt = start or 0, step or 1, dtype or "i64"
        return exact_case("core.arange", name, seed, f"{dt}: {description}", lambda rng: [],
                          lambda xs: torch.arange(s, end, st, dtype=torch_dtype(dt)),
                          "torch.arange(start, end, step, dtype=dtype)", attrs)

    cases += [
        arange("default_i64", 1211, None, 5, None, None, "defaults: 0..5 in i64."),
        arange("start_step_i64", 1212, 2, 11, 3, "i64", "start 2, end 11, step 3."),
        arange("step2_i32", 1213, 1, 8, 2, "i32", "start 1, end 8, step 2."),
        arange("f32", 1214, 0, 7, None, "f32", "0..7."),
        arange("large_f32", 1215, 16777200, 16777216, 4, "f32", "below 2^24: still exact."),
        arange("f16", 1216, 0, 2048, 128, "f16", "up to 2^11 in steps of 128."),
        arange("bf16", 1217, 0, 256, 16, "bf16", "up to 2^8 in steps of 16."),
        arange("single_element_i64", 1218, 3, 4, None, "i64", "one element."),
        arange("step_beyond_end_i32", 1219, 5, 7, 10, "i32", "a step past the end: one element."),
        arange("uneven_f32", 1220, 0, 10, 4, "f32", "0, 4, 8."),
    ]

    def fill(op: str, name: str, seed: int, shape: list[int], dtype: str | None, value: Any, description: str,
             notes: str = "") -> Case:
        attrs: dict[str, Any] = {"shape": shape}
        if value is not None:
            attrs["value"] = value
        if dtype is not None:
            attrs["dtype"] = dtype
        dt = torch_dtype(dtype or "f32")
        call = {
            "core.zeros": (lambda xs: torch.zeros(shape, dtype=dt), "torch.zeros(shape, dtype=dtype)"),
            "core.ones": (lambda xs: torch.ones(shape, dtype=dt), "torch.ones(shape, dtype=dtype)"),
            "core.full": (lambda xs: torch.full(shape, attr_float(value), dtype=dt), "torch.full(shape, value, dtype=dtype)"),
        }[op]
        return exact_case(op, name, seed, f"{dtype or 'f32'} {shape}: {description}", lambda rng: [], call[0], call[1],
                          attrs, notes)

    for op, base in (("core.zeros", 1230), ("core.ones", 1240)):
        cases += [
            fill(op, "default_f32", base + 1, [3], None, None, "default dtype f32, rank 1."),
            fill(op, "f16", base + 2, [2, 1, 3], "f16", None, "rank 3."),
            fill(op, "rank6_bf16", base + 3, [1, 2, 1, 2, 1, 2], "bf16", None, "rank 6."),
            fill(op, "i64", base + 4, [2, 3], "i64", None, "i64."),
            fill(op, "i32", base + 5, [4], "i32", None, "i32."),
            fill(op, "bool", base + 6, [2, 2], "bool", None, "bool: false for zeros, true for ones."),
        ]
    cases += [
        fill("core.full", "default_f32", 1251, [2, 3], None, 0.1, "value 0.1, default dtype f32."),
        fill("core.full", "nan_f32", 1252, [3], "f32", "nan", "value NaN."),
        fill("core.full", "neg_inf_f32", 1253, [2, 2], "f32", "-inf", "value -inf."),
        fill("core.full", "int_value_f32", 1254, [2], "f32", 7, "an integer value for a float dtype."),
        fill("core.full", "double_rounding_f16", 1255, [2, 2], "f16", F16_DOUBLE_ROUNDING, "a value that rounds differently through f32.",
             ROUNDING_NOTES),
        fill("core.full", "rank6_bf16", 1257, [1, 2, 1, 1, 2, 1], "bf16", 0.1, "rank 6, value 0.1."),
        fill("core.full", "max_i64", 1258, [2], "i64", I64_MAX, "the largest i64."),
        fill("core.full", "min_i64", 1259, [2, 1], "i64", I64_MIN, "the smallest i64."),
        fill("core.full", "min_i32", 1260, [3], "i32", I32_MIN, "the smallest i32."),
        fill("core.full", "true_bool", 1261, [2, 3], "bool", True, "true."),
        fill("core.full", "false_bool", 1262, [4], "bool", False, "false."),
    ]

    def full_like(name: str, seed: int, dtype: str, shape: list[int], value: Any, target: str | None,
                  description: str, notes: str = "") -> Case:
        layout = layout_of(name)
        attrs: dict[str, Any] = {"value": value}
        if target is not None:
            attrs["dtype"] = target
        kw = {} if target is None else {"dtype": torch_dtype(target)}
        return exact_case("core.full_like", name, seed, f"x {dtype} {shape}: {description}",
                          lambda rng: [("x", layout_input(rng, shape, dtype, layout))],
                          lambda xs: torch.full_like(xs[0], attr_float(value), **kw),
                          "torch.full_like(x, value, dtype=dtype)", attrs, notes)

    cases += [
        full_like("same_f32", 1271, "f32", [2, 3], 2.5, None, "value 2.5, x's dtype."),
        full_like("f16", 1272, "f16", [3], 0.1, None, "value 0.1 in f16."),
        full_like("bf16_to_f16", 1273, "bf16", [2, 2], F16_DOUBLE_ROUNDING, "f16", "bf16 x, f16 result, double rounding.",
                  ROUNDING_NOTES),
        full_like("f32_to_i64", 1274, "f32", [2, 1, 2], 3, "i64", "f32 x, i64 result."),
        full_like("i32", 1275, "i32", [4], -7, None, "i32."),
        full_like("i64_to_bool", 1276, "i64", [2, 2], True, "bool", "i64 x, bool result."),
        full_like("bool_to_bf16", 1277, "bool", [3], "inf", "bf16", "bool x, bf16 result, value inf."),
        full_like("rank6_bool", 1278, "bool", [1, 2, 1, 2, 1, 2], False, None, "rank 6, false."),
        full_like("permuted_f32", 1279, "f32", [2, 3, 4], "nan", None, "a permuted x, value NaN."),
        full_like("expanded_i64", 1280, "i64", [3, 2], I64_MAX, None, "an expanded x, the largest i64."),
    ]
    return cases


# ---------------------------------------------------------------------------------------------
# Elementwise, comparison and logic ops (docs/specs/graph-ir.md §3.2). Each op is an `OpSpec`;
# `ew_case` turns an op, a dtype and input shapes (or explicit values) into a Case.

INF, NAN = float("inf"), float("nan")
I32_MIN, I32_MAX = -(2**31), 2**31 - 1
I64_MIN, I64_MAX = -(2**63), 2**63 - 1
# Ranges of random integer inputs: small enough that add/sub/mul don't overflow (the wrap cases
# cover overflow on purpose).
INT_RANGE = {"i32": (-1000, 1000), "i64": (-(2**30), 2**30)}


@dataclasses.dataclass(frozen=True)
class OpSpec:
    op: str
    inputs: tuple[str, ...]
    # The PyTorch call on tensors (and the case's attributes, bound by the caller).
    fn: Callable[..., Any]
    text: str  # reference text, with the input names
    # Float results computed in f64 and rounded once (transcendentals and pow), so the bytes don't
    # depend on the CPU's vectorized kernels. PyTorch's own result in the dtype under test is
    # checked against the tolerance.
    f64: bool = False
    # Default range of random float inputs, per input.
    ranges: tuple[tuple[float, float], ...] = ()
    notes: str = ""


F64_NOTES = (
    "out is computed in f64 from the inputs and rounded once to the dtype under test, so the bytes "
    "don't depend on the CPU's vectorized kernels; torch in the dtype itself meets the tolerance "
    "(checked by the generator)."
)
NAN_NOTES = "Expected NaN must be NaN (any NaN matches any NaN) and expected ±inf must be the same inf."
WRAP_NOTES = "Integer overflow wraps (two's complement), as in PyTorch (graph-ir.md §3.1.8)."
TIE_NOTES = "Equal values pick either operand; inputs avoid -0.0/0.0 ties, where the choice would show."


def _binary(op: str, fn: Callable[..., Any], text: str, **kw: Any) -> OpSpec:
    return OpSpec(op=op, inputs=("a", "b"), fn=fn, text=text, **kw)


def _unary(op: str, fn: Callable[..., Any], text: str, **kw: Any) -> OpSpec:
    return OpSpec(op=op, inputs=("x",), fn=fn, text=text, **kw)


ADD = _binary("core.add", torch.add if torch else None, "torch.add(a, b)")
SUB = _binary("core.sub", torch.sub if torch else None, "torch.sub(a, b)")
MUL = _binary("core.mul", torch.mul if torch else None, "torch.mul(a, b)")
DIV = _binary("core.div", torch.div if torch else None, "torch.div(a, b)", ranges=((-2.0, 2.0), (0.5, 2.5)))
POW = _binary(
    "core.pow", torch.pow if torch else None, "torch.pow(a, b)", f64=True, ranges=((0.1, 4.0), (-3.0, 3.0))
)
MAXIMUM = _binary("core.maximum", torch.maximum if torch else None, "torch.maximum(a, b)", notes=TIE_NOTES)
MINIMUM = _binary("core.minimum", torch.minimum if torch else None, "torch.minimum(a, b)", notes=TIE_NOTES)
NEG = _unary("core.neg", torch.neg if torch else None, "torch.neg(x)")
ABS = _unary("core.abs", torch.abs if torch else None, "torch.abs(x)")
EXP = _unary("core.exp", torch.exp if torch else None, "torch.exp(x)", f64=True, ranges=((-10.0, 10.0),))
LOG = _unary("core.log", torch.log if torch else None, "torch.log(x)", f64=True, ranges=((0.01, 100.0),))
SQRT = _unary("core.sqrt", torch.sqrt if torch else None, "torch.sqrt(x)", f64=True, ranges=((0.0, 100.0),))
RSQRT = _unary("core.rsqrt", torch.rsqrt if torch else None, "torch.rsqrt(x)", f64=True, ranges=((0.01, 100.0),))
SIN = _unary("core.sin", torch.sin if torch else None, "torch.sin(x)", f64=True, ranges=((-10.0, 10.0),))
COS = _unary("core.cos", torch.cos if torch else None, "torch.cos(x)", f64=True, ranges=((-10.0, 10.0),))
TANH = _unary("core.tanh", torch.tanh if torch else None, "torch.tanh(x)", f64=True, ranges=((-5.0, 5.0),))
EQ = _binary("core.eq", torch.eq if torch else None, "torch.eq(a, b)")
NE = _binary("core.ne", torch.ne if torch else None, "torch.ne(a, b)")
LT = _binary("core.lt", torch.lt if torch else None, "torch.lt(a, b)")
LE = _binary("core.le", torch.le if torch else None, "torch.le(a, b)")
GT = _binary("core.gt", torch.gt if torch else None, "torch.gt(a, b)")
GE = _binary("core.ge", torch.ge if torch else None, "torch.ge(a, b)")
AND = _binary("core.and", torch.logical_and if torch else None, "torch.logical_and(a, b)")
OR = _binary("core.or", torch.logical_or if torch else None, "torch.logical_or(a, b)")
NOT = _unary("core.not", torch.logical_not if torch else None, "torch.logical_not(x)")
WHERE = OpSpec(
    op="core.where", inputs=("cond", "a", "b"), fn=torch.where if torch else None, text="torch.where(cond, a, b)"
)


def random_input(rng: Any, shape: list[int], dtype: str, rng_range: tuple[float, float] = (-2.0, 2.0)) -> Any:
    """Random values of `dtype`: uniform floats in `rng_range`, integers in `INT_RANGE`, fair bools."""
    if dtype == "bool":
        return torch.from_numpy(rng.integers(0, 2, size=shape, dtype=np.int64)).to(torch.bool)
    if dtype in INTS:
        return integers(rng, shape, dtype, *INT_RANGE[dtype])
    return uniform(rng, shape, dtype, *rng_range)


def ties_input(rng: Any, shape: list[int], dtype: str) -> Any:
    """Small integers (as `dtype`), so that comparisons see many equal pairs."""
    if dtype == "bool":
        return random_input(rng, shape, dtype)
    return integers(rng, shape, "i64", -3, 4).to(torch_dtype(dtype))


def ew_case(
    spec: OpSpec,
    name: str,
    seed: int,
    dtype: str,
    description: str,
    shapes: list[list[int]] | None = None,
    values: list[list[Any]] | None = None,
    make: Callable[[Any, list[int], str], Any] | None = None,
    attributes: dict[str, Any] | None = None,
    fn: Callable[..., Any] | None = None,
    text: str | None = None,
    notes: str = "",
) -> Case:
    """A case of an elementwise op. Inputs are `values` (lists, with `shapes` if given) or random
    data of `shapes` (`make`, default `random_input` with the op's ranges). `fn`/`text` override the
    op's call (for attributes)."""
    fn = fn or spec.fn
    text = text or spec.text
    dtypes = ["bool" if n == "cond" else dtype for n in spec.inputs]

    def inputs(rng: Any) -> list[tuple[str, Any]]:
        out = []
        for i, (n, dt) in enumerate(zip(spec.inputs, dtypes)):
            shape = shapes[i] if shapes is not None else None
            if values is not None:
                out.append((n, from_list(values[i], dt, shape)))
            elif make is not None and dt == dtype:
                out.append((n, make(rng, shape, dt)))
            else:
                r = spec.ranges[i] if i < len(spec.ranges) else (-2.0, 2.0)
                out.append((n, random_input(rng, shape, dt, r)))
        return out

    f64 = spec.f64 and dtype in FLOATS

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        if f64:
            return [("out", fn(*[x.double() for x in xs]).to(torch_dtype(dtype)))]
        return [("out", fn(*xs))]

    probe = fn(*[torch.zeros(1, dtype=torch_dtype(d)) for d in dtypes])
    out_dtype = DTYPE_OF_TORCH()[probe.dtype]
    all_notes = " ".join(x for x in (spec.notes, notes, F64_NOTES if f64 else "") if x)
    return Case(
        op=spec.op,
        name=name,
        description=description,
        seed=seed,
        attributes=attributes or {},
        inputs=inputs,
        reference=reference,
        reference_text=f"{text} in f64, rounded once to {dtype}" if f64 else text,
        tolerance=elementwise_tol(out_dtype),
        notes=all_notes,
        native=(lambda xs: fn(*xs)) if f64 else None,
    )


def DTYPE_OF_TORCH() -> dict[Any, str]:  # noqa: N802 - mirrors DTYPE_OF
    return {torch_dtype(n): n for n in DTYPE_NAMES}


def wrap_values(dtype: str) -> tuple[list[int], list[int]]:
    lo, hi = (I32_MIN, I32_MAX) if dtype == "i32" else (I64_MIN, I64_MAX)
    a = [hi, lo, hi, lo, -1, 1, 0, hi // 2 + 7, lo // 3, 46341 if dtype == "i32" else 3037000500, hi, lo]
    b = [1, -1, hi, lo, lo, hi, lo, hi // 2 + 9, -5, 46341 if dtype == "i32" else 3037000500, -1, 1]
    return a, b


def binary_arith_cases(spec: OpSpec, seed: int, special: tuple[list[float], list[float]] | None) -> list[Case]:
    """Shared case list of add, sub and mul: every dtype, broadcasting, large values, wrap-around."""
    cases = [
        ew_case(spec, "same_shape_f32", seed + 1, "f32", "Same shape [3, 4].", [[3, 4], [3, 4]]),
        ew_case(spec, "broadcast_row_f32", seed + 2, "f32", "[2, 3, 4] and [1, 1, 4].", [[2, 3, 4], [1, 1, 4]]),
        ew_case(spec, "broadcast_both_f32", seed + 3, "f32", "[2, 1, 4] and [1, 3, 1]: both sides broadcast to [2, 3, 4].", [[2, 1, 4], [1, 3, 1]]),
        ew_case(spec, "broadcast_rank_f32", seed + 4, "f32", "[2, 3, 4] and [4]: different ranks, size-1 dims are prepended.", [[2, 3, 4], [4]]),
        ew_case(spec, "broadcast_scalar_f32", seed + 5, "f32", "[1] and [2, 3]: a scalar on the left.", [[1], [2, 3]]),
        ew_case(spec, "large_f32", seed + 6, "f32", "Large magnitudes (up to 1e18) in [3, 4].", [[3, 4], [3, 4]], make=lambda rng, s, d: uniform(rng, s, d, -1e18, 1e18)),
        ew_case(spec, "broadcast_f16", seed + 7, "f16", "[2, 3, 4] and [2, 1, 4] in f16.", [[2, 3, 4], [2, 1, 4]]),
        ew_case(spec, "broadcast_bf16", seed + 8, "bf16", "[2, 3, 4] and [2, 1, 4] in bf16.", [[2, 3, 4], [2, 1, 4]]),
        ew_case(spec, "broadcast_i64", seed + 9, "i64", "[3, 4] and [1, 4] in i64.", [[3, 4], [1, 4]]),
        ew_case(spec, "broadcast_rank_i32", seed + 10, "i32", "[2, 3, 4] and [3, 1] in i32: different ranks.", [[2, 3, 4], [3, 1]]),
    ]
    for i, dt in enumerate(INTS):
        a, b = wrap_values(dt)
        cases.append(ew_case(spec, f"wrap_{dt}", seed + 11 + i, dt, f"Overflow at the {dt} limits wraps around, [12].", values=[a, b], notes=WRAP_NOTES))
    a, b = wrap_values("i64")
    cases.append(
        ew_case(spec, "wrap_broadcast_i64", seed + 13, "i64", "i64 overflow with broadcasting: [12, 1] and [3].",
                [[12, 1], [3]], values=[a, [I64_MAX, I64_MIN, -1]], notes=WRAP_NOTES)
    )
    if special is not None:
        cases.append(
            ew_case(spec, "special_values_f32", seed + 14, "f32", "Signed zeros, infinities, NaN and overflow, [3, 4].",
                    [[3, 4], [3, 4]], values=list(special),
                    notes=NAN_NOTES + " The tolerance can't see the sign of zero; the bytes keep it.")
        )
    return cases


UNARY_SPECIAL = {
    "core.exp": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 88.0, 89.0, -87.0, -104.0, 1e-30],
    "core.log": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 1e-30, 1e30, 2.718281828459045, 0.5, 3e38],
    "core.sqrt": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 1e-30, 1e30, 2.0, 0.25, 3e38],
    "core.rsqrt": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 1e-30, 1e30, 2.0, 0.25, 3e38],
    "core.sin": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 3.14159265, 100.0, -100.0, 1e-30, 1.5707964],
    "core.cos": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 3.14159265, 100.0, -100.0, 1e-30, 1.5707964],
    "core.tanh": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 20.0, -20.0, 1e-30, 0.5, 9.0],
    "core.neg": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 3e38, -3e38, F32_MIN_NORMAL, 0.5, -2.5],
    "core.abs": [0.0, -0.0, INF, -INF, NAN, 1.0, -1.0, 3e38, -3e38, -F32_MIN_NORMAL, 0.5, -2.5],
}


def unary_float_cases(spec: OpSpec, seed: int) -> list[Case]:
    return [
        ew_case(spec, "random_f32", seed + 1, "f32", "Random [3, 4].", [[3, 4]]),
        ew_case(spec, "random_rank4_f32", seed + 2, "f32", "Random [2, 1, 3, 2]: a rank-4 input with a size-1 dim.", [[2, 1, 3, 2]]),
        ew_case(spec, "random_f16", seed + 3, "f16", "Random [3, 4] in f16.", [[3, 4]]),
        ew_case(spec, "random_bf16", seed + 4, "bf16", "Random [3, 4] in bf16.", [[3, 4]]),
        ew_case(spec, "special_values_f32", seed + 5, "f32", "Signed zeros, infinities, NaN, tiny and large values, [12].",
                values=[UNARY_SPECIAL[spec.op]], notes=NAN_NOTES),
    ]


def int_unary_cases(spec: OpSpec, seed: int) -> list[Case]:
    cases = []
    for i, dt in enumerate(INTS):
        lo, hi = (I32_MIN, I32_MAX) if dt == "i32" else (I64_MIN, I64_MAX)
        cases.append(ew_case(spec, f"random_{dt}", seed + 1 + 2 * i, dt, f"Random [3, 4] in {dt}.", [[3, 4]]))
        cases.append(ew_case(spec, f"limits_{dt}", seed + 2 + 2 * i, dt, f"The {dt} limits: the minimum stays unchanged (wraps).",
                             values=[[lo, lo + 1, hi, -1, 0, 1, -7, 7]], notes=WRAP_NOTES))
    return cases


def minmax_cases(spec: OpSpec, seed: int) -> list[Case]:
    nan_a = [NAN, 1.0, NAN, -INF, INF, 2.0, -1.0, 3.0, NAN, 0.5, -INF, 7.0]
    nan_b = [1.0, NAN, NAN, 5.0, -INF, 2.0, -2.0, 3.0, -INF, -0.5, INF, NAN]
    cases = [
        ew_case(spec, "broadcast_f32", seed + 1, "f32", "[2, 3, 4] and [3, 1].", [[2, 3, 4], [3, 1]]),
        ew_case(spec, "ties_f32", seed + 2, "f32", "Small integers in f32 [4, 4]: many equal pairs.", [[4, 4], [4, 4]], make=ties_input),
        ew_case(spec, "broadcast_f16", seed + 3, "f16", "[2, 3, 4] and [1, 4] in f16.", [[2, 3, 4], [1, 4]]),
        ew_case(spec, "broadcast_bf16", seed + 4, "bf16", "[2, 3, 4] and [1, 4] in bf16.", [[2, 3, 4], [1, 4]]),
        ew_case(spec, "broadcast_i64", seed + 5, "i64", "[3, 4] and [4] in i64.", [[3, 4], [4]]),
        ew_case(spec, "broadcast_i32", seed + 6, "i32", "[3, 4] and [3, 1] in i32.", [[3, 4], [3, 1]]),
        ew_case(spec, "limits_i64", seed + 7, "i64", "The i64 limits.", values=[[I64_MIN, I64_MAX, 0, -1], [I64_MAX, I64_MIN, I64_MIN, I64_MAX]]),
        ew_case(spec, "nan_f32", seed + 8, "f32", "NaN in either or both operands propagates; infinities, [12].",
                values=[nan_a, nan_b], notes=NAN_NOTES),
        ew_case(spec, "nan_bf16", seed + 9, "bf16", "NaN propagation in bf16, [12].", values=[nan_a, nan_b], notes=NAN_NOTES),
    ]
    return cases


def clamp_case(name: str, seed: int, dtype: str, description: str, lo: Any, hi: Any, shape: list[int] | None = None,
               values: list[Any] | None = None, notes: str = "") -> Case:
    attrs = {k: v for k, v in (("min", lo), ("max", hi)) if v is not None}

    def as_number(v: Any) -> Any:
        return float(v) if isinstance(v, str) else v

    def fn(x: Any) -> Any:
        return torch.clamp(x, None if lo is None else as_number(lo), None if hi is None else as_number(hi))

    return ew_case(
        CLAMP, name, seed, dtype, description, [shape] if shape else None,
        values=[values] if values is not None else None,
        make=lambda rng, s, d: random_input(rng, s, d, (-3.0, 3.0)) if d in FLOATS else integers(rng, s, d, -50, 50),
        attributes=attrs, fn=fn, text="torch.clamp(x, min, max)",
        notes=" ".join(x for x in (notes, "Bounds are exact in the dtype under test.") if x),
    )


CLAMP = _unary("core.clamp", None, "torch.clamp(x, min, max)")


def clamp_cases(seed: int) -> list[Case]:
    nan_x = [NAN, -2.0, -1.0, 0.0, 1.0, 2.0, INF, -INF, NAN, 0.25, -0.75, 3.0]
    return [
        clamp_case("both_f32", seed + 1, "f32", "min -1.5, max 0.75 on [3, 4].", -1.5, 0.75, [3, 4]),
        clamp_case("min_only_f32", seed + 2, "f32", "min only (0.0) on [2, 3, 2].", 0.0, None, [2, 3, 2]),
        clamp_case("max_only_f32", seed + 3, "f32", "max only (-0.5) on [12].", None, -0.5, [12]),
        clamp_case("equal_bounds_f32", seed + 4, "f32", "min = max = 0.5 on [6].", 0.5, 0.5, [6]),
        clamp_case("both_f16", seed + 5, "f16", "min -1.5, max 0.75 in f16.", -1.5, 0.75, [3, 4]),
        clamp_case("both_bf16", seed + 6, "bf16", "min -1.5, max 0.75 in bf16.", -1.5, 0.75, [3, 4]),
        clamp_case("both_i64", seed + 7, "i64", "min -10, max 20 in i64.", -10, 20, [3, 4]),
        clamp_case("min_only_i32", seed + 8, "i32", "min only (-5) in i32.", -5, None, [3, 4]),
        clamp_case("max_only_i32", seed + 9, "i32", "max only (7) in i32.", None, 7, [3, 4]),
        clamp_case("limits_i64", seed + 10, "i64", "Bounds at the i64 limits.", I64_MIN, I64_MAX - 1, values=[I64_MIN, I64_MAX, 0, -1]),
        clamp_case("nan_f32", seed + 11, "f32", "NaN elements stay NaN; infinities are clamped.", -1.0, 1.0, values=nan_x, notes=NAN_NOTES),
        clamp_case("nan_bound_f32", seed + 12, "f32", "A NaN bound makes every element NaN (PyTorch).", "nan", 1.0, values=nan_x, notes=NAN_NOTES),
    ]


def compare_cases(spec: OpSpec, seed: int) -> list[Case]:
    nan_a = [NAN, 1.0, NAN, INF, -INF, INF, 0.0, -0.0, 2.0, -INF, NAN, F32_MIN_NORMAL]
    nan_b = [1.0, NAN, NAN, INF, INF, -INF, -0.0, 0.0, 2.0, -INF, INF, 0.0]
    a64, b64 = [I64_MIN, I64_MAX, 2**53 + 1, -(2**40), 7, 0], [I64_MAX, I64_MAX, 2**53, -(2**40), -7, 0]
    cases = [
        ew_case(spec, "ties_f32", seed + 1, "f32", "Small integers in f32, [2, 3, 4] and [3, 4]: many equal pairs.", [[2, 3, 4], [3, 4]], make=ties_input),
        ew_case(spec, "broadcast_f32", seed + 2, "f32", "Random [2, 1, 4] and [3, 1].", [[2, 1, 4], [3, 1]]),
        ew_case(spec, "ties_f16", seed + 3, "f16", "Small integers in f16, [3, 4] and [4].", [[3, 4], [4]], make=ties_input),
        ew_case(spec, "ties_bf16", seed + 4, "bf16", "Small integers in bf16, [3, 4] and [3, 1].", [[3, 4], [3, 1]], make=ties_input),
        ew_case(spec, "ties_i32", seed + 5, "i32", "Small integers in i32, [3, 4] and [1, 4].", [[3, 4], [1, 4]], make=ties_input),
        ew_case(spec, "limits_i64", seed + 6, "i64", "Large i64 values (beyond 2^53) and the limits, [6].", values=[a64, b64]),
        ew_case(spec, "nan_f32", seed + 7, "f32", "NaN, infinities and signed zeros, [12].", values=[nan_a, nan_b],
                notes="NaN compares false, except in ne (true); -0.0 equals 0.0."),
    ]
    if spec.op in ("core.eq", "core.ne"):
        cases.append(ew_case(spec, "broadcast_bool", seed + 8, "bool", "bool [2, 3, 4] and [3, 1].", [[2, 3, 4], [3, 1]]))
    return cases


def logic_cases(spec: OpSpec, seed: int) -> list[Case]:
    if spec.op == "core.not":
        return [
            ew_case(spec, "random_bool", seed + 1, "bool", "Random [3, 4].", [[3, 4]]),
            ew_case(spec, "rank5_bool", seed + 2, "bool", "Random [2, 1, 2, 3, 2].", [[2, 1, 2, 3, 2]]),
        ]
    return [
        ew_case(spec, "same_shape_bool", seed + 1, "bool", "Random [3, 4].", [[3, 4], [3, 4]]),
        ew_case(spec, "broadcast_bool", seed + 2, "bool", "[2, 1, 4] and [3, 1].", [[2, 1, 4], [3, 1]]),
        ew_case(spec, "truth_table_bool", seed + 3, "bool", "Every input pair, [4].",
                values=[[False, False, True, True], [False, True, False, True]]),
    ]


def where_cases(seed: int) -> list[Case]:
    def case(name: str, s: int, dt: str, shapes: list[list[int]], description: str) -> Case:
        return ew_case(WHERE, name, s, dt, description, shapes)

    return [
        case("same_shape_f32", seed + 1, "f32", [[3, 4], [3, 4], [3, 4]], "cond, a and b all [3, 4]."),
        case("broadcast3_f32", seed + 2, "f32", [[2, 1, 4], [3, 1], [1]], "cond [2, 1, 4], a [3, 1], b [1]: three-way broadcast to [2, 3, 4]."),
        case("broadcast_cond_f32", seed + 3, "f32", [[4], [2, 3, 4], [2, 3, 4]], "cond [4] against a, b [2, 3, 4]."),
        case("broadcast_f16", seed + 4, "f16", [[3, 1], [1, 4], [3, 4]], "f16, cond [3, 1], a [1, 4], b [3, 4]."),
        case("broadcast_bf16", seed + 5, "bf16", [[3, 4], [4], [3, 1]], "bf16, cond [3, 4], a [4], b [3, 1]."),
        case("broadcast_i64", seed + 6, "i64", [[2, 3], [2, 3], [1]], "i64, cond [2, 3], a [2, 3], b [1]."),
        case("broadcast_i32", seed + 7, "i32", [[1, 3], [2, 1], [2, 3]], "i32, cond [1, 3], a [2, 1], b [2, 3]."),
        case("broadcast_bool", seed + 8, "bool", [[3, 4], [1, 4], [3, 1]], "bool a and b, cond [3, 4], a [1, 4], b [3, 1]."),
        ew_case(WHERE, "nan_f32", seed + 9, "f32", "NaN and infinities are selected like any value, [6].",
                values=[[True, False, True, False, True, False], [NAN, 1.0, INF, 2.0, -INF, 3.0], [0.0, NAN, 1.0, -INF, 2.0, INF]],
                notes=NAN_NOTES),
    ]


ADD_SPECIAL = (
    [0.0, -0.0, -0.0, INF, -INF, NAN, 1.0, 1e38, 3e38, 1.5, -2.25, 0.1],
    [-0.0, 0.0, -0.0, -INF, -INF, 1.0, NAN, 1e38, 3e38, -1.5, 2.25, 0.2],
)
SUB_SPECIAL = (
    [0.0, -0.0, -0.0, INF, INF, NAN, 1.0, 3e38, -3e38, 1.5, -2.25, 0.3],
    [0.0, 0.0, -0.0, INF, -INF, 1.0, NAN, -3e38, 3e38, 1.5, 2.25, 0.1],
)
MUL_SPECIAL = (
    [0.0, -0.0, -0.0, INF, -INF, NAN, 1.0, 1e38, -1e-30, 0.0, -2.25, 3e38],
    [INF, 1.0, -0.0, -INF, 2.0, 0.0, NAN, 10.0, 1e-30, -1.0, 4.0, -3e38],
)
DIV_SPECIAL = (
    [1.0, -1.0, 1.0, 0.0, INF, 1.0, -1.0, NAN, 3e38, -0.0, 6.0, INF],
    [0.0, 0.0, -0.0, 0.0, INF, INF, INF, 1.0, 1e-10, 2.0, -3.0, -2.0],
)
POW_SPECIAL = (
    [1.0, 0.0, 0.0, -2.0, -2.0, NAN, -8.0, 2.0, INF, -INF, 4.0, -3.0],
    [NAN, 0.0, -1.0, 3.0, 0.5, 0.0, 1.0 / 3.0, 1000.0, -1.0, 3.0, 0.5, 2.0],
)
# Negative finite bases: even and odd integer exponents (real results) and non-integer exponents
# (NaN), each sign of exponent.
POW_NEGATIVE_MIXED = (
    [-2.0, -2.0, -2.0, -0.5, -3.0, -1.5, -4.0, -1.0, -2.5, -8.0, -0.25, -1.0],
    [2.0, 3.0, 0.5, -2.0, -1.0, 2.5, 0.25, -0.5, 4.0, 1.0 / 3.0, -3.0, 1000.0],
)

# Zero and infinite bases and exponents (C99 Annex F pow, which torch.pow follows).
POW_SPECIAL_LIMITS = (
    [0.0, -0.0, -0.0, -0.0, 0.0, INF, -INF, -INF, -INF, -1.0, 0.5, 0.5, 2.0, 2.0, -1.0, 1.0],
    [2.0, 3.0, -1.0, -2.0, 0.5, 0.0, -1.0, 2.0, -3.0, INF, INF, -INF, INF, -INF, -INF, INF],
)


def elementwise_cases() -> list[Case]:
    cases = binary_arith_cases(ADD, 100, ADD_SPECIAL)
    cases += binary_arith_cases(SUB, 500, SUB_SPECIAL)
    cases += binary_arith_cases(MUL, 520, MUL_SPECIAL)
    cases += [
        ew_case(DIV, "broadcast_f32", 541, "f32", "[2, 3, 4] and [4].", [[2, 3, 4], [4]]),
        ew_case(DIV, "same_shape_f32", 542, "f32", "Same shape [3, 4], signed denominators.", [[3, 4], [3, 4]],
                make=lambda rng, s, d: uniform(rng, s, d, -4.0, 4.0)),
        ew_case(DIV, "broadcast_f16", 543, "f16", "[3, 4] and [3, 1] in f16.", [[3, 4], [3, 1]]),
        ew_case(DIV, "broadcast_bf16", 544, "bf16", "[3, 4] and [1, 4] in bf16.", [[3, 4], [1, 4]]),
        ew_case(DIV, "special_values_f32", 545, "f32", "Division by ±0, infinities, NaN and overflow, [12].",
                values=list(DIV_SPECIAL), notes=NAN_NOTES),
        ew_case(POW, "broadcast_f32", 551, "f32", "Positive bases [2, 3, 4], exponents [4].", [[2, 3, 4], [4]]),
        ew_case(
            POW, "negative_base_f32", 552, "f32", "Negative bases with integer exponents give real results, [12].",
            values=[[-2.0, -2.0, -2.0, -0.5, -3.0, -1.0, -1.0, -1.5, -4.0, -10.0, -0.25, -7.0],
                    [2.0, 3.0, -1.0, -2.0, 0.0, 1001.0, 1000.0, 4.0, 5.0, 3.0, -3.0, 1.0]]),
        ew_case(POW, "negative_base_mixed_f32", 557, "f32",
                "Negative bases with even, odd and non-integer exponents, [12]: non-integer exponents give NaN.",
                values=list(POW_NEGATIVE_MIXED), notes=NAN_NOTES),
        ew_case(POW, "negative_base_mixed_f16", 558, "f16",
                "Negative bases with even, odd and non-integer exponents in f16, [12].",
                values=list(POW_NEGATIVE_MIXED), notes=NAN_NOTES),
        ew_case(POW, "broadcast_f16", 553, "f16", "Positive bases [3, 4], exponents [3, 1] in f16.", [[3, 4], [3, 1]]),
        ew_case(POW, "broadcast_bf16", 554, "bf16", "Positive bases [3, 4], exponents [4] in bf16.", [[3, 4], [4]]),
        ew_case(POW, "special_values_f32", 555, "f32", "0^0, 1^NaN, NaN^0, 0^-1, negative bases with fractional exponents, overflow, [12].",
                values=list(POW_SPECIAL), notes=NAN_NOTES + " pow(1, NaN) = pow(NaN, 0) = 1, as in PyTorch and C."),
        ew_case(POW, "zero_inf_limits_f32", 556, "f32", "Signed zero and infinite bases, infinite exponents, [16].",
                values=list(POW_SPECIAL_LIMITS),
                notes=NAN_NOTES + " The sign of a zero or infinite result follows the base for odd integer exponents."),
    ]
    cases += minmax_cases(MAXIMUM, 560)
    cases += minmax_cases(MINIMUM, 580)
    for spec, seed in ((NEG, 600), (ABS, 620)):
        cases += unary_float_cases(spec, seed)
        cases += int_unary_cases(spec, seed + 10)
    for spec, seed in ((EXP, 640), (LOG, 650), (SQRT, 660), (RSQRT, 670), (SIN, 680), (COS, 690), (TANH, 700)):
        cases += unary_float_cases(spec, seed)
    cases += clamp_cases(710)
    cases += where_cases(730)
    for spec, seed in ((EQ, 750), (NE, 760), (LT, 770), (LE, 780), (GT, 790), (GE, 800)):
        cases += compare_cases(spec, seed)
    for spec, seed in ((AND, 810), (OR, 820), (NOT, 830)):
        cases += logic_cases(spec, seed)
    return cases


# ---------------------------------------------------------------------------------------------
# Reductions, matmul, softmax, cumsum and top_k (docs/specs/graph-ir.md §3.2 "Reduction", "Linear
# algebra", "Other"). Sums, means, cumulative sums and softmax are computed in f64 and rounded once
# to the dtype under test (like matmul); PyTorch's own result in the dtype is checked against the
# tolerance. max/min, argmax/argmin and top_k select values, so they are exact. Integer sums wrap,
# and `i32` sums and cumulative sums stay `i32` (graph-ir.md §3.1.2: PyTorch's i64 result is cast).
# Attributes are written as a graph would write them (negative axes, defaults left out); the Rust
# tests normalize them like the IR analysis does. Half-precision sums use positive inputs, so a
# cancellation near zero doesn't turn the f32 accumulation error into a large relative error.

F32_REDUCTION = F32_MATMUL  # testing-strategy.md §2: reductions and matmul, rtol 1e-3


def reduction_tol(dtype: str) -> dict[str, Any]:
    if dtype in INTS:
        return EXACT
    return F32_REDUCTION if dtype == "f32" else LOW_PRECISION


ACCUMULATION_NOTES = (
    "out is computed in f64 from the inputs and rounded once to the dtype under test; torch in the dtype "
    "itself meets the tolerance (checked by the generator). f16/bf16 accumulate in f32 (graph-ir.md §3.1.8)."
)
ARG_NOTES = "Ties give the lowest index; NaN counts as larger (argmax) and smaller (argmin) than every number, so the first NaN wins."
TOPK_NOTES = (
    "torch.topk does not fix the order of equal values, so the reference is the stable sort it equals "
    "otherwise (values checked against torch.topk by the generator): sorted, equal values in index order, "
    "NaN larger than every number (graph-ir.md §3.1.8)."
)
SOFTMAX_SPECIAL_NOTES = (
    "As in PyTorch: a row with NaN or +inf is NaN everywhere, a row of only -inf is NaN everywhere, and -inf "
    "next to finite values gives 0 (log_softmax: -inf)."
)


def case_input(rng: Any, name: str, shape: list[int] | None, dtype: str, values: list[Any] | None,
               make: Callable[[Any, list[int], str], Any] | None) -> Any:
    """The `x` of a case: explicit values, `make`, or random data as the view the name asks for."""
    if values is not None:
        return from_list(values, dtype, shape)
    if make is not None:
        return make(rng, shape, dtype)
    return layout_input(rng, shape, dtype, layout_of(name))


def positive(rng: Any, shape: list[int], dtype: str) -> Any:
    return uniform(rng, shape, dtype, 0.1, 2.0)


def below_one(rng: Any, shape: list[int], dtype: str) -> Any:
    return uniform(rng, shape, dtype, 0.5, 1.0)


def with_layout_notes(name: str, notes: str) -> str:
    layout = layout_of(name)
    return (LAYOUT_NOTES[layout] + " " + notes).strip() if layout else notes


REDUCE_FNS = {
    "core.sum": "torch.sum",
    "core.mean": "torch.mean",
    "core.max": "torch.amax",
    "core.min": "torch.amin",
}


def reduce_case(op: str, name: str, seed: int, dtype: str, shape: list[int] | None, dims: list[int] | None,
                keepdim: bool | None, description: str, values: list[Any] | None = None,
                make: Callable[[Any, list[int], str], Any] | None = None, notes: str = "") -> Case:
    attrs: dict[str, Any] = {}
    if dims is not None:
        attrs["dim"] = dims
    if keepdim is not None:
        attrs["keepdim"] = keepdim
    fn = {"core.sum": torch.sum, "core.mean": torch.mean, "core.max": torch.amax, "core.min": torch.amin}[op]

    def call(x: Any) -> Any:
        axes = tuple(range(x.dim())) if dims is None else tuple(dims)
        return as_rank1(fn(x, dim=axes, keepdim=bool(keepdim)))

    accumulates = op in ("core.sum", "core.mean") and dtype in FLOATS

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        x = xs[0]
        if accumulates:
            return [("out", call(x.double()).to(x.dtype))]
        # i32 sums: PyTorch returns i64; the IR keeps i32 (wrapping), §3.1.2.
        return [("out", call(x).to(x.dtype))]

    text = f"{REDUCE_FNS[op]}(x, dim, keepdim)"
    all_notes = " ".join(n for n in (notes, ACCUMULATION_NOTES if accumulates else "",
                                       "Without dim every dim is reduced; a result PyTorch returns as 0-dim is [1] here (graph-ir.md §3.1.5)." if dims is None and not keepdim else "") if n)
    if op == "core.sum" and dtype == "i32":
        text += ".to(torch.int32)"
    return Case(
        op=op, name=name, description=f"{dtype} {shape if shape else len(values or [])}: {description}", seed=seed,
        attributes=attrs, inputs=lambda rng: [("x", case_input(rng, name, shape, dtype, values, make))],
        reference=reference, reference_text=f"{text} in f64, rounded once to {dtype}" if accumulates else text,
        tolerance=EXACT if op in ("core.max", "core.min") else reduction_tol(dtype),
        notes=with_layout_notes(name, all_notes),
        native=(lambda xs: call(xs[0])) if accumulates else None,
    )


def first_extremum(x: Any, dim: int, largest: bool) -> Any:
    """argmax/argmin computed independently of torch (NumPy: first occurrence, NaN first), as i64."""
    a = x.double().numpy()
    return torch.from_numpy(np.asarray((np.argmax if largest else np.argmin)(a, axis=dim), dtype=np.int64))


def arg_case(op: str, name: str, seed: int, dtype: str, shape: list[int] | None, dim: int, description: str,
             keepdim: bool | None = None, index_dtype: str | None = None, values: list[Any] | None = None,
             make: Callable[[Any, list[int], str], Any] | None = None, notes: str = "") -> Case:
    attrs: dict[str, Any] = {"dim": dim}
    if keepdim is not None:
        attrs["keepdim"] = keepdim
    if index_dtype is not None:
        attrs["dtype"] = index_dtype
    largest = op == "core.argmax"
    fn = torch.argmax if largest else torch.argmin
    out_dtype = torch_dtype(index_dtype or "i64")

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        x = xs[0]
        out = fn(x, dim, keepdim=bool(keepdim))
        expected = first_extremum(x, dim, largest)
        if not torch.equal(out.reshape(expected.shape), expected):
            raise SystemExit(f"{op}/{name}: torch.{fn.__name__} does not return the first index")
        return [("out", as_rank1(out).to(out_dtype))]

    text = f"torch.{fn.__name__}(x, dim, keepdim)" + (".to(torch.int32)" if index_dtype == "i32" else "")
    return Case(
        op=op, name=name, description=f"{dtype} {shape if shape else len(values or [])}: {description}", seed=seed,
        attributes=attrs, inputs=lambda rng: [("x", case_input(rng, name, shape, dtype, values, make))],
        reference=reference, reference_text=text, tolerance=EXACT,
        notes=with_layout_notes(name, " ".join(n for n in (ARG_NOTES, notes) if n)),
    )


def cumsum_case(name: str, seed: int, dtype: str, shape: list[int] | None, dim: int, description: str,
                values: list[Any] | None = None, make: Callable[[Any, list[int], str], Any] | None = None,
                notes: str = "") -> Case:
    floats = dtype in FLOATS

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        x = xs[0]
        if floats:
            return [("out", torch.cumsum(x.double(), dim).to(x.dtype))]
        return [("out", torch.cumsum(x, dim).to(x.dtype))]

    text = "torch.cumsum(x, dim)" + (".to(torch.int32)" if dtype == "i32" else "")
    return Case(
        op="core.cumsum", name=name, description=f"{dtype} {shape if shape else len(values or [])}: {description}",
        seed=seed, attributes={"dim": dim},
        inputs=lambda rng: [("x", case_input(rng, name, shape, dtype, values, make))],
        reference=reference, reference_text=f"{text} in f64, rounded once to {dtype}" if floats else text,
        tolerance=reduction_tol(dtype),
        notes=with_layout_notes(name, " ".join(n for n in (notes, ACCUMULATION_NOTES if floats else "") if n)),
        native=(lambda xs: torch.cumsum(xs[0], dim)) if floats else None,
    )


def softmax_case(op: str, name: str, seed: int, dtype: str, shape: list[int] | None, dim: int, description: str,
                 values: list[Any] | None = None, make: Callable[[Any, list[int], str], Any] | None = None,
                 notes: str = "") -> Case:
    fn = torch.softmax if op == "core.softmax" else torch.log_softmax
    text = f"torch.{fn.__name__}(x, dim)"
    return Case(
        op=op, name=name, description=f"{dtype} {shape if shape else len(values or [])}: {description}", seed=seed,
        attributes={"dim": dim}, inputs=lambda rng: [("x", case_input(rng, name, shape, dtype, values, make))],
        reference=lambda xs: [("out", fn(xs[0].double(), dim).to(xs[0].dtype))],
        reference_text=f"{text} in f64, rounded once to {dtype}", tolerance=reduction_tol(dtype),
        notes=with_layout_notes(name, " ".join(n for n in (notes, F64_NOTES) if n)),
        native=lambda xs: fn(xs[0], dim),
    )


def topk_case(name: str, seed: int, dtype: str, shape: list[int] | None, k: int, description: str,
              dim: int | None = None, largest: bool | None = None, index_dtype: str | None = None,
              values: list[Any] | None = None, make: Callable[[Any, list[int], str], Any] | None = None,
              notes: str = "") -> Case:
    attrs: dict[str, Any] = {"k": k}
    for key, v in (("dim", dim), ("largest", largest), ("dtype", index_dtype)):
        if v is not None:
            attrs[key] = v
    d = -1 if dim is None else dim
    lg = True if largest is None else largest

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        x = xs[0]
        v, i = torch.sort(x, dim=d, descending=lg, stable=True)
        v, i = v.narrow(d, 0, k), i.narrow(d, 0, k)
        tv, _ = torch.topk(x, k, d, lg, sorted=True)
        if not torch.equal(v.nan_to_num(7.0), tv.nan_to_num(7.0)) or not torch.equal(v.isnan(), tv.isnan()):
            raise SystemExit(f"core.top_k/{name}: the stable sort's values differ from torch.topk")
        if not torch.equal(torch.gather(x, d, i).isnan(), v.isnan()):
            raise SystemExit(f"core.top_k/{name}: indices don't point at the values")
        return [("values", v), ("indices", i.to(torch_dtype(index_dtype or "i64")))]

    return Case(
        op="core.top_k", name=name, description=f"{dtype} {shape if shape else len(values or [])}: {description}",
        seed=seed, attributes=attrs, inputs=lambda rng: [("x", case_input(rng, name, shape, dtype, values, make))],
        reference=reference,
        reference_text="torch.sort(x, dim, descending=largest, stable=True), first k along dim (= torch.topk(x, k, dim, largest, sorted=True) with ties in index order)",
        tolerance=EXACT, notes=with_layout_notes(name, " ".join(n for n in (TOPK_NOTES, notes) if n)),
    )


def ties(rng: Any, shape: list[int], dtype: str) -> Any:
    """Small integers (as `dtype`): many equal values."""
    return integers(rng, shape, "i64", -2, 3).to(torch_dtype(dtype))


def sparse_ties(n: int, first: int, step: int, value: float, rows: int = 1) -> list[float]:
    """`rows` rows of `n` zeros with `value` at every `step`-th position from `first`: the maximum is
    tied many times, far into the row, to catch parallel reductions that don't keep the first index."""
    row = [value if i >= first and (i - first) % step == 0 else 0.0 for i in range(n)]
    return row * rows


def reduction_cases() -> list[Case]:
    cases: list[Case] = []
    nan_rows = [1.0, NAN, 3.0, -INF, 2.0, 5.0, INF, -1.0, NAN, NAN, 0.5, 4.0, -INF, -INF, -INF, -INF]
    for op, base in (("core.sum", 1300), ("core.mean", 1340)):
        def r(name: str, seed: int, dtype: str, shape: list[int] | None, dims: list[int] | None,
              keepdim: bool | None, description: str, **kw: Any) -> Case:
            return reduce_case(op, name, seed, dtype, shape, dims, keepdim, description, **kw)

        cases += [
            r("dim_f32", base + 1, "f32", [3, 4], [1], None, "dim [1]."),
            r("dims_keepdim_f32", base + 2, "f32", [2, 3, 4], [0, 2], True, "dims [0, 2], keepdim."),
            r("all_f32", base + 3, "f32", [2, 3, 4], None, None, "no dim: a full reduction to [1]."),
            r("all_keepdim_f32", base + 4, "f32", [2, 3, 4], None, True, "no dim, keepdim: [1, 1, 1]."),
            r("listed_all_f32", base + 5, "f32", [3, 2], [-1, 0], None, "every dim listed (dim [-1, 0]): [1]."),
            r("negative_dim_f32", base + 6, "f32", [2, 3, 4], [-2], False, "dim [-2], keepdim false given."),
            r("rank6_f32", base + 7, "f32", [2, 1, 3, 1, 2, 2], [1, 2, 5], None, "rank 6, dims [1, 2, 5]."),
            r("long_row_f32", base + 8, "f32", [4, 1024], [1], None, "rows of 1024: a long accumulation."),
            r("dim_f16", base + 9, "f16", [3, 16], [1], None, "f16, dim [1], positive values.", make=positive),
            r("dims_bf16", base + 10, "bf16", [2, 3, 8], [0, 2], True, "bf16, dims [0, 2], keepdim, positive values.",
              make=positive),
            r("long_row_f16", base + 11, "f16", [2, 4096], [1], None,
              "f16 rows of 4096 values in [0.5, 1): the sums (~3070) pass 2^11, where an f16 accumulator stops "
              "growing (the spacing is 2 there).", make=below_one),
            r("large_f16", base + 12, "f16", [4, 512], [-1], None,
              "f16 values near 100, rows of 512: sums near 5.1e4, just inside the f16 range.",
              make=lambda rng, s, d: uniform(rng, s, d, 95.0, 105.0)),
            r("permuted_f32", base + 13, "f32", [2, 3, 4], [0, 1], None, "permute, then reduce dims [0, 1]."),
            r("transposed_f32", base + 14, "f32", [3, 5], [1], True, "transpose, then reduce dim [1], keepdim."),
            r("strided_f32", base + 15, "f32", [3, 4], None, None, "a stepped slice, then a full reduction."),
            r("nan_f32", base + 16, "f32", [4, 4], [1], None, "NaN and ±inf: NaN propagates, inf + -inf is NaN.",
              values=nan_rows, notes=NAN_NOTES),
        ]
    cases += [
        reduce_case("core.sum", "dim_i64", 1321, "i64", [3, 4], [0], None, "i64, dim [0]."),
        reduce_case("core.sum", "all_i32", 1322, "i32", [2, 3, 4], None, None, "i32, a full reduction: the result stays i32."),
        reduce_case("core.sum", "wrap_i64", 1323, "i64", [3, 3], [1], None, "Overflow at the i64 limits wraps around.",
                    values=[I64_MAX, 1, 0, I64_MIN, -1, 0, I64_MAX, I64_MAX, 2], notes=WRAP_NOTES),
        reduce_case("core.sum", "wrap_i32", 1324, "i32", [3, 3], [-1], None, "Overflow at the i32 limits wraps around.",
                    values=[I32_MAX, 1, 0, I32_MIN, -1, 0, I32_MAX, I32_MAX, 2], notes=WRAP_NOTES),
        reduce_case("core.sum", "overflow_f16", 1325, "f16", [2, 1024], [1], None,
                    "f16 values near 1000: the sums (~1e6) overflow to inf.",
                    make=lambda rng, s, d: uniform(rng, s, d, 900.0, 1100.0), notes=NAN_NOTES),
        reduce_case("core.sum", "permuted_i64", 1326, "i64", [2, 3, 2], [2], True, "permute, then reduce dim [2], keepdim."),
        reduce_case("core.mean", "overflowing_sum_f16", 1361, "f16", [2, 4096], [1], None,
                    "f16 values near 1000, rows of 4096: the intermediate sum (~4e6) is beyond the f16 range, the mean isn't.",
                    make=lambda rng, s, d: uniform(rng, s, d, 900.0, 1100.0)),
    ]
    for op, base in (("core.max", 1380), ("core.min", 1420)):
        def m(name: str, seed: int, dtype: str, shape: list[int] | None, dims: list[int] | None,
              keepdim: bool | None, description: str, **kw: Any) -> Case:
            return reduce_case(op, name, seed, dtype, shape, dims, keepdim, description, **kw)

        cases += [
            m("dim_f32", base + 1, "f32", [3, 4], [1], None, "dim [1]."),
            m("dims_keepdim_f32", base + 2, "f32", [2, 3, 4], [0, 2], True, "dims [0, 2], keepdim."),
            m("all_f32", base + 3, "f32", [2, 3, 4], None, None, "no dim: a full reduction to [1]."),
            m("all_keepdim_f16", base + 4, "f16", [2, 3, 4], None, True, "f16, no dim, keepdim."),
            m("negative_dim_bf16", base + 5, "bf16", [2, 3, 4], [-1], None, "bf16, dim [-1]."),
            m("dim_i64", base + 6, "i64", [3, 4], [0], None, "i64, dim [0]."),
            m("dims_i32", base + 7, "i32", [2, 3, 4], [1, 2], None, "i32, dims [1, 2]."),
            m("limits_i64", base + 8, "i64", [2, 3], [1], None, "The i64 limits.",
              values=[I64_MIN, I64_MAX, 0, I64_MIN, I64_MIN + 1, -1]),
            m("ties_f32", base + 9, "f32", [4, 6], [1], None, "Small integers: many equal values.", make=ties),
            m("rank6_f32", base + 10, "f32", [2, 1, 3, 1, 2, 2], [0, 3, 4], None, "rank 6, dims [0, 3, 4]."),
            m("permuted_f32", base + 11, "f32", [2, 3, 4], [1], None, "permute, then reduce dim [1]."),
            m("transposed_f16", base + 12, "f16", [3, 5], [0], True, "transpose, then reduce dim [0], keepdim."),
            m("expanded_i32", base + 13, "i32", [3, 4], [0, 1], None, "expand, then reduce every dim."),
            m("nan_f32", base + 14, "f32", [4, 4], [1], None, "NaN propagates; ±inf; a row of -inf.", values=nan_rows,
              notes=NAN_NOTES),
            m("nan_dim0_f32", base + 15, "f32", [4, 4], [0], None, "NaN along dim 0.", values=nan_rows, notes=NAN_NOTES),
            m("long_nan_f32", base + 16, "f32", [2, 1024], [1], None, "A NaN far into a row of 1024; the other row has none.",
              values=[NAN if i == 777 else float(i % 13) for i in range(1024)] + [float(i % 17) - 8.0 for i in range(1024)],
              notes=NAN_NOTES),
        ]
    for op, base in (("core.argmax", 1460), ("core.argmin", 1500)):
        def a(name: str, seed: int, dtype: str, shape: list[int] | None, dim: int, description: str, **kw: Any) -> Case:
            return arg_case(op, name, seed, dtype, shape, dim, description, **kw)

        sign = 1.0 if op == "core.argmax" else -1.0
        cases += [
            a("dim1_f32", base + 1, "f32", [3, 5], 1, "dim 1."),
            a("dim0_keepdim_f32", base + 2, "f32", [4, 3], 0, "dim 0, keepdim.", keepdim=True),
            a("negative_dim_f32", base + 3, "f32", [2, 3, 4], -2, "dim -2."),
            a("rank1_f32", base + 4, "f32", [7], 0, "rank 1: the result is [1]."),
            a("rank6_f32", base + 5, "f32", [2, 1, 3, 1, 4, 2], 4, "rank 6, dim 4."),
            a("dim_f16", base + 6, "f16", [3, 6], 1, "f16."),
            a("dim_bf16", base + 7, "bf16", [3, 6], 1, "bf16."),
            a("dim_i64", base + 8, "i64", [3, 6], 1, "i64 input."),
            a("dim_i32", base + 9, "i32", [6, 3], 0, "i32 input, dim 0."),
            a("i32_index_f32", base + 10, "f32", [3, 5], 1, "dtype i32: i32 indices.", index_dtype="i32"),
            a("i32_index_keepdim_i64", base + 11, "i64", [2, 3, 4], 2, "i64 input, dtype i32, keepdim.",
              index_dtype="i32", keepdim=True),
            a("ties_f32", base + 12, "f32", [6, 8], 1, "Small integers: many ties.", make=ties),
            a("ties_dim0_i32", base + 13, "i32", [8, 6], 0, "Small integers along dim 0: many ties.", make=ties),
            a("long_ties_f32", base + 14, "f32", [2, 1024], 1,
              "The extremum is tied 10 times per row, from index 100 (row 0) and 333 (row 1).",
              values=sparse_ties(1024, 100, 97, 5.0 * sign)[:1024] + sparse_ties(1024, 333, 61, 5.0 * sign)[:1024]),
            a("nan_f32", base + 15, "f32", [4, 4], 1, "NaN, ±inf and a row of -inf.", values=nan_rows),
            a("long_nan_f32", base + 16, "f32", [2, 1024], 1, "Two NaN far into a row of 1024; the other row has none.",
              values=[NAN if i in (600, 901) else float(i % 13) for i in range(1024)]
              + [float(i % 17) - 8.0 for i in range(1024)]),
            a("all_neg_inf_f32", base + 17, "f32", [2, 3], 1, "Rows of only -inf and of only +inf: index 0.",
              values=[-INF, -INF, -INF, INF, INF, INF]),
            a("permuted_f32", base + 18, "f32", [3, 4, 2], 1, "permute, then dim 1."),
            a("transposed_i64", base + 19, "i64", [4, 5], 0, "transpose, then dim 0."),
        ]
    for i, d in enumerate((0, 1, 2)):
        cases.append(cumsum_case(f"dim{d}_f32", 1541 + i, "f32", [3, 4, 5], d, f"dim {d}."))
    cases += [
        cumsum_case("negative_dim_f32", 1544, "f32", [2, 3, 4], -1, "dim -1."),
        cumsum_case("rank1_f32", 1545, "f32", [9], 0, "rank 1."),
        cumsum_case("rank6_f32", 1546, "f32", [2, 1, 3, 1, 2, 3], 2, "rank 6, dim 2."),
        cumsum_case("long_row_f32", 1547, "f32", [2, 1024], 1, "rows of 1024."),
        cumsum_case("dim_f16", 1548, "f16", [3, 16], 1, "f16, positive values.", make=positive),
        cumsum_case("dim0_bf16", 1549, "bf16", [8, 3], 0, "bf16 along dim 0, positive values.", make=positive),
        cumsum_case("long_row_f16", 1550, "f16", [2, 4096], 1,
                    "f16 rows of 4096 values in [0.5, 1): an f16 accumulator stops growing at 2048 (the spacing is 2 "
                    "there), about 1300 elements before the end.", make=below_one),
        cumsum_case("dim0_i64", 1551, "i64", [4, 3], 0, "i64 along dim 0."),
        cumsum_case("dim1_i32", 1552, "i32", [3, 5], 1, "i32: the result stays i32."),
        cumsum_case("wrap_i64", 1553, "i64", [2, 4], 1, "Overflow at the i64 limits wraps around.",
                    values=[I64_MAX, 1, 1, I64_MIN, I64_MIN, -1, I64_MAX, 5], notes=WRAP_NOTES),
        cumsum_case("wrap_i32", 1554, "i32", [4, 2], 0, "Overflow at the i32 limits wraps around, along dim 0.",
                    values=[I32_MAX, I32_MIN, 1, -1, 1, I32_MAX, I32_MIN, 3], notes=WRAP_NOTES),
        cumsum_case("permuted_f32", 1555, "f32", [2, 3, 4], 1, "permute, then dim 1."),
        cumsum_case("transposed_i32", 1556, "i32", [3, 4], 0, "transpose, then dim 0."),
        cumsum_case("nan_f32", 1557, "f32", [2, 6], 1, "NaN and ±inf propagate along the row.",
                    values=[1.0, NAN, 2.0, 3.0, -1.0, 0.5, 1.0, INF, 2.0, -INF, 3.0, 4.0], notes=NAN_NOTES),
    ]
    special = [1000.0, 1001.0, 999.0, 990.0,  # large: no overflow
               -INF, 0.5, -INF, 1.5,  # masked entries
               -INF, -INF, -INF, -INF,  # all masked: NaN
               NAN, 1.0, 2.0, 3.0,  # NaN: the row is NaN
               INF, 1.0, 2.0, 3.0,  # +inf: the row is NaN
               -1000.0, -1001.0, -999.0, -1000.5]  # large negative
    for op, base in (("core.softmax", 1600), ("core.log_softmax", 1640)):
        def s(name: str, seed: int, dtype: str, shape: list[int] | None, dim: int, description: str, **kw: Any) -> Case:
            return softmax_case(op, name, seed, dtype, shape, dim, description, **kw)

        cases += [
            s("last_dim_f32", base + 1, "f32", [3, 8], -1, "dim -1."),
            s("dim0_f32", base + 2, "f32", [5, 3], 0, "dim 0."),
            s("rank4_f32", base + 3, "f32", [2, 3, 2, 4], 2, "rank 4, dim 2."),
            s("rank1_f32", base + 4, "f32", [6], 0, "rank 1."),
            s("last_dim_f16", base + 5, "f16", [3, 8], 1, "f16."),
            s("last_dim_bf16", base + 6, "bf16", [3, 8], 1, "bf16."),
            s("long_row_f32", base + 7, "f32", [2, 1000], 1, "rows of 1000 (a vocabulary-like length)."),
            s("long_row_f16", base + 8, "f16", [2, 256], 1, "f16 rows of 256."),
            s("special_f32", base + 9, "f32", [6, 4], 1,
              "Large values (1000, 1001), -inf entries, a row of -inf, NaN, +inf, large negative values.",
              values=special, notes=SOFTMAX_SPECIAL_NOTES + " " + NAN_NOTES),
            s("large_f16", base + 10, "f16", [2, 4], 1, "f16 values near 1000 and -1000: no overflow.",
              values=[1000.0, 1001.0, 998.0, 996.0, -1000.0, -1001.0, -999.0, -997.0]),
            s("permuted_f32", base + 11, "f32", [2, 3, 4], 0, "permute, then dim 0."),
            s("transposed_f32", base + 12, "f32", [4, 5], 1, "transpose, then dim 1."),
            s("strided_f16", base + 13, "f16", [3, 4], 1, "a stepped slice, then dim 1."),
        ]
    cases += [
        topk_case("largest_f32", 1701, "f32", [3, 8], 3, "k 3 along the last dim (defaults)."),
        topk_case("smallest_f32", 1702, "f32", [3, 8], 3, "k 3, largest false.", largest=False),
        topk_case("k1_f32", 1703, "f32", [4, 6], 1, "k 1.", dim=1),
        topk_case("k_full_f32", 1704, "f32", [2, 7], 7, "k = the dim size: a full sort.", dim=-1, largest=True),
        topk_case("k_full_smallest_f32", 1705, "f32", [2, 7], 7, "k = the dim size, smallest first.", largest=False),
        topk_case("dim0_f32", 1706, "f32", [6, 3], 2, "k 2 along dim 0.", dim=0),
        topk_case("negative_dim_f32", 1707, "f32", [2, 5, 3], 4, "k 4 along dim -2.", dim=-2),
        topk_case("rank6_f32", 1708, "f32", [2, 1, 2, 1, 5, 2], 3, "rank 6, k 3 along dim 4.", dim=4),
        topk_case("f16", 1709, "f16", [3, 8], 4, "f16, k 4."),
        topk_case("bf16", 1710, "bf16", [3, 8], 4, "bf16, k 4, smallest first.", largest=False),
        topk_case("i32_index_f32", 1711, "f32", [3, 8], 5, "dtype i32: i32 indices.", index_dtype="i32"),
        topk_case("ties_f32", 1712, "f32", [4, 10], 10, "Small integers: every value is tied; k = 10.", make=ties),
        topk_case("ties_smallest_f32", 1713, "f32", [4, 10], 6, "Small integers, smallest first, k 6.", make=ties,
                  largest=False),
        topk_case("ties_dim0_f16", 1714, "f16", [10, 3], 7, "f16 ties along dim 0, k 7.", make=ties, dim=0),
        topk_case("long_ties_f32", 1715, "f32", [2, 1024], 12,
                  "The maximum is tied 10 times per row, far into rows of 1024; k 12.",
                  values=sparse_ties(1024, 100, 97, 5.0) + sparse_ties(1024, 333, 61, 5.0)),
        topk_case("nan_f32", 1716, "f32", [2, 8], 8, "NaN, ±inf: NaN first, in index order.",
                  values=[1.0, NAN, INF, 3.0, NAN, -INF, 2.0, 3.0, NAN, NAN, NAN, 0.5, -INF, INF, 0.5, NAN]),
        topk_case("nan_smallest_f32", 1717, "f32", [2, 8], 8, "NaN, ±inf, smallest first: NaN last.", largest=False,
                  values=[1.0, NAN, INF, 3.0, NAN, -INF, 2.0, 3.0, NAN, NAN, NAN, 0.5, -INF, INF, 0.5, NAN]),
        topk_case("nan_k2_i32_index_f32", 1718, "f32", [2, 8], 2, "NaN with k 2 and i32 indices.", index_dtype="i32",
                  values=[1.0, 7.0, INF, 3.0, NAN, -INF, 2.0, 3.0, 4.0, 4.0, 1.0, 0.5, -INF, 9.0, 0.5, 9.0]),
        topk_case("permuted_f32", 1719, "f32", [3, 4, 5], 2, "permute, then k 2 along dim 1.", dim=1),
        topk_case("transposed_f32", 1720, "f32", [5, 4], 3, "transpose, then k 3 along dim -1."),
    ]
    return cases


def matmul_cases() -> list[Case]:
    return [
        matmul_case("2d_f32", 201, "f32", [3, 5], [5, 4], "[3, 5] @ [5, 4]."),
        matmul_case("2d_k64_f32", 202, "f32", [8, 64], [64, 16], "[8, 64] @ [64, 16]: a longer reduction."),
        matmul_case("batched_3d_f32", 203, "f32", [2, 3, 5], [2, 5, 4], "[2, 3, 5] @ [2, 5, 4]."),
        matmul_case("broadcast_batch_4d_f32", 204, "f32", [2, 1, 3, 5], [1, 3, 5, 4], "[2, 1, 3, 5] @ [1, 3, 5, 4] -> [2, 3, 3, 4]: broadcast batch dims."),
        matmul_case("2d_f16", 205, "f16", [3, 5], [5, 4], "[3, 5] @ [5, 4] in f16."),
        matmul_case("batched_3d_f16", 206, "f16", [2, 3, 5], [2, 5, 4], "[2, 3, 5] @ [2, 5, 4] in f16."),
        matmul_case("2d_bf16", 207, "bf16", [3, 5], [5, 4], "[3, 5] @ [5, 4] in bf16."),
        matmul_case("broadcast_batch_4d_bf16", 208, "bf16", [2, 1, 3, 5], [1, 3, 5, 4], "[2, 1, 3, 5] @ [1, 3, 5, 4] in bf16."),
        matmul_case("rank3_rank2_f32", 209, "f32", [2, 3, 4], [4, 5], "[2, 3, 4] @ [4, 5]: a rank-2 b against a batch."),
        matmul_case("rank2_rank4_f32", 210, "f32", [3, 4], [2, 2, 4, 5], "[3, 4] @ [2, 2, 4, 5]: a rank-2 a against two batch dims."),
        matmul_case("broadcast_ranks_f16", 211, "f16", [2, 1, 3, 4], [3, 4, 2], "[2, 1, 3, 4] @ [3, 4, 2] -> [2, 3, 3, 2] in f16: different batch ranks, both broadcast."),
        matmul_case("k1_f32", 212, "f32", [3, 1], [1, 4], "[3, 1] @ [1, 4]: k = 1, an outer product."),
        matmul_case("k1_batched_bf16", 213, "bf16", [2, 3, 1], [2, 1, 2], "[2, 3, 1] @ [2, 1, 2] in bf16: k = 1."),
        matmul_case("k256_f32", 214, "f32", [4, 256], [256, 3], "[4, 256] @ [256, 3]: k = 256."),
        matmul_case("k256_f16", 215, "f16", [2, 4, 256], [256, 3], "[2, 4, 256] @ [256, 3] in f16: k = 256."),
        matmul_case("k256_bf16", 216, "bf16", [4, 256], [256, 3], "[4, 256] @ [256, 3] in bf16: k = 256."),
        matmul_case("rank6_f32", 217, "f32", [2, 1, 2, 1, 2, 3], [1, 2, 1, 2, 3, 2], "rank 6 on both sides, broadcast batch dims."),
        matmul_case("vector_rows_f32", 218, "f32", [2, 1, 1, 4], [1, 3, 4, 2], "[2, 1, 1, 4] @ [1, 3, 4, 2]: one-row a, broadcast batches."),
        matmul_case("transposed_f32", 219, "f32", [2, 3, 4], [4, 2], "a is a transposed view: [2, 3, 4] @ [4, 2]."),
        matmul_case("permuted_f16", 220, "f16", [3, 2, 4], [4, 3], "a is a permuted view in f16: [3, 2, 4] @ [4, 3]."),
    ]


# ---------------------------------------------------------------------------------------------
# nn ops (docs/specs/graph-ir.md §3.3). Params go to the sidecar's `params` key, after the inputs
# (Case.params, docs/testing-strategy.md §3.2); an absent optional param is left out and the case
# name says so (`no_bias_…`). Float references are computed in f64 from the inputs and params and
# rounded once to the dtype under test (like matmul), so the bytes don't depend on the CPU's kernels;
# PyTorch's own result in the dtype under test is checked against the tolerance. Tolerances:
# contractions (`linear`, conv) and the norms are reductions (rtol 1e-3 in f32), activations and
# the average pools elementwise; `embedding`, `dropout` and `max_pool2d` only move values, so they
# are exact.

NN_F64_NOTES = (
    "out is computed in f64 from the inputs and params and rounded once to the dtype under test, so the "
    "bytes don't depend on the CPU's kernels; torch in the dtype itself meets the tolerance (checked by the "
    "generator)."
)
NN_HALF_NOTES = " f16/bf16 compute in f32 (graph-ir.md §3.1.8)."


def nn_case(op: str, name: str, seed: int, description: str, attributes: dict[str, Any],
            tensors: Callable[[Any], list[tuple[str, Any]]], params: tuple[str, ...] | None,
            fn: Callable[[dict[str, Any]], Any], text: str, tolerance: dict[str, Any], notes: str = "",
            f64: bool = True, input_name: str = "x") -> Case:
    """An nn case: `tensors` builds the inputs, then the present params (in catalog order); `fn`
    computes the output from a dict of them. With `f64`, the reference is `fn` on f64 copies, rounded
    once to the output dtype, and `fn` on the tensors themselves must meet the tolerance."""

    names = (input_name,) + (params or ())

    def named(xs: list[Any], cast: bool) -> dict[str, Any]:
        assert len(xs) == len(names), (op, name, len(xs), names)
        return {n: (t.double() if cast and t.is_floating_point() else t) for n, t in zip(names, xs)}

    def reference(xs: list[Any]) -> list[tuple[str, Any]]:
        dtype = next(t.dtype for t in xs if t.is_floating_point())
        out = fn(named(xs, f64))
        return [("out", out.to(dtype))]

    notes = with_layout_notes(name, " ".join(n for n in (notes, NN_F64_NOTES if f64 else "") if n))
    return Case(op=op, name=name, description=description, seed=seed, attributes=attributes, inputs=tensors,
                reference=reference, reference_text=text + (" in f64, rounded once to the dtype" if f64 else ""),
                tolerance=tolerance, notes=notes, native=(lambda xs: fn(named(xs, False))) if f64 else None,
                params=params)


def x_input(rng: Any, name: str, shape: list[int], dtype: str, low: float = -2.0, high: float = 2.0) -> Any:
    """`x` of an nn case: uniform in [low, high), as the view the case name asks for (see LAYOUTS)."""
    layout = layout_of(name)
    if layout is None:
        x = uniform(rng, shape, dtype, low, high)
    else:
        view = layout_input(rng, shape, dtype, layout)
        x = view * ((high - low) / 4.0) + (low + high) / 2.0 if (low, high) != (-2.0, 2.0) else view
    # Values that round to a subnormal of the dtype become 0 (graph-ir.md §3.1.8: fixtures have none).
    return x.masked_fill((x != 0) & (x.abs() < torch.finfo(x.dtype).tiny), 0.0)


# Activations. `values` lists are chosen so that no output is subnormal in the dtype under test
# (the generator refuses those): large negative inputs stop where the result would leave the normal range.
ACTIVATIONS: dict[str, tuple[Callable[..., Any], str]] = {
    "nn.relu": (lambda x: F.relu(x), "F.relu(x)"),
    "nn.leaky_relu": (lambda x, negative_slope=0.01: F.leaky_relu(x, negative_slope),
                      "F.leaky_relu(x, negative_slope)"),
    "nn.gelu": (lambda x: F.gelu(x), "F.gelu(x)"),
    "nn.gelu_tanh": (lambda x: F.gelu(x, approximate="tanh"), 'F.gelu(x, approximate="tanh")'),
    "nn.silu": (lambda x: F.silu(x), "F.silu(x)"),
    "nn.sigmoid": (lambda x: torch.sigmoid(x), "torch.sigmoid(x)"),
    "nn.softplus": (lambda x, beta=1.0, threshold=20.0: F.softplus(x, beta, threshold), "F.softplus(x, beta, threshold)"),
    "nn.mish": (lambda x: F.mish(x), "F.mish(x)"),
}
ACT_NAN = "NaN propagates. " + NAN_NOTES
# Far negative inputs of softplus and mish: tiny but normal f32 results. The default f32 atol (1e-5) would
# accept 0 for all of them, so these cases use atol 0 (rtol unchanged): a stricter tolerance, not a looser one.
TAIL_VALUES = [-2.2, -2.25, -2.3, -2.99, -3.0, -3.01, -4.0, -10.0, -16.0, -17.0, -20.0, -30.0, -50.0, -80.0, -85.0]
TAIL_TOL = {"exact": False, "atol": 0.0, "rtol": 1e-4}
TAIL_NOTES = (
    "atol 0 (stricter than the f32 default 1e-5, which would accept 0 for every value here): the results are "
    "tiny but normal, and log(1 + t) with t = exp(x) rounds to 0 in f32 below x = -16.6. Values around -3 (softplus) "
    "and -2.25 (mish) sit on both sides of where Polypous switches from a series to the plain formula."
)
# Tail values left out of the bf16 activation cases (bf16 has f32's exponent range, so tiny results are
# normal there and rtol 1e-2 applies to them).
BF16_TAIL_LEFT_OUT = {"nn.gelu": (-6.0, -5.0), "nn.gelu_tanh": (-10.0, -6.0, -5.0)}
TAIL_BF16_NOTES = {
    "nn.gelu": "x = -5 and -6 are left out: there torch's own bf16 kernel misses rtol 1e-2 (1 + erf cancels in "
    "f32), so the case couldn't check it.",
    "nn.gelu_tanh": "x = -5, -6 and -10 are left out: at -5 and -6 torch's own bf16 kernel misses rtol 1e-2 (1 + tanh "
    "cancels in f32), and from about -6.2 on even torch's f64 result is 0 (1 + tanh(u) cancels in f64), while "
    "the true value (about -1.2e-37 at -10, which Polypous's sigmoid form gives) is a normal bf16 number.",
}


def act_case(op: str, name: str, seed: int, dtype: str, description: str, shape: list[int] | None = None,
             values: list[Any] | None = None, attributes: dict[str, Any] | None = None,
             low: float = -4.0, high: float = 4.0, notes: str = "",
             tolerance: dict[str, Any] | None = None) -> Case:
    fn, text = ACTIVATIONS[op]
    attrs = attributes or {}

    def tensors(rng: Any) -> list[tuple[str, Any]]:
        if values is not None:
            return [("x", from_list(values, dtype, shape))]
        return [("x", x_input(rng, name, shape or [], dtype, low, high))]

    half = NN_HALF_NOTES if dtype != "f32" and op != "nn.relu" else ""
    size = shape if shape is not None else [len(values or [])]
    return nn_case(op, name, seed, f"{dtype} {size}: {description}", attrs, tensors, None,
                   lambda d: fn(d["x"], **attrs), text, tolerance or elementwise_tol(dtype), (notes + half).strip())


def activation_cases() -> list[Case]:
    cases: list[Case] = []
    special = [NAN, INF, -INF, -0.0, 0.0, 1.0, -1.0]
    # Large and tail values per op; f32 and the f16 range.
    large = {
        "nn.relu": [-3e38, -1e30, -1e4, -1.5, 1.5, 1e4, 1e30, 3e38],
        "nn.leaky_relu": [-3e36, -1e30, -1e4, -1.5, 1.5, 1e4, 1e30, 3e38],
        "nn.gelu": [-1e30, -10.0, -6.0, -5.0, -4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 4.0, 6.0, 10.0, 1e4, 1e30],
        "nn.gelu_tanh": [-1e30, -10.0, -6.0, -5.0, -4.0, -3.0, 3.0, 4.0, 6.0, 10.0, 1e4, 1e13, 1e30],
        "nn.silu": [-1e30, -85.0, -80.0, -30.0, -10.0, 10.0, 30.0, 80.0, 100.0, 1e4, 1e30],
        "nn.sigmoid": [-1e30, -87.0, -80.0, -30.0, -10.0, 10.0, 17.0, 30.0, 80.0, 100.0, 1e30],
        "nn.softplus": [-85.0, -80.0, -30.0, -17.0, -10.0, 10.0, 15.0, 19.5, 20.5, 30.0, 100.0, 1e4, 1e30],
        "nn.mish": [-85.0, -80.0, -30.0, -10.0, 10.0, 19.5, 20.5, 30.0, 100.0, 1e4, 1e30],
    }
    large_half = {
        "nn.relu": [-6e4, -1e3, -1.5, 1.5, 1e3, 6e4],
        "nn.leaky_relu": [-6e4, -1e3, -1.5, 1.5, 1e3, 6e4],
        "nn.gelu": [-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 4.0, 6.0, 1e3, 6e4],
        "nn.gelu_tanh": [-4.0, -3.5, -3.0, -2.5, 2.5, 3.0, 4.0, 6.0, 1e3, 6e4],
        "nn.silu": [-11.0, -10.0, -8.0, -5.0, 5.0, 8.0, 10.0, 1e3, 6e4],
        "nn.sigmoid": [-9.0, -8.0, -5.0, 5.0, 8.0, 10.0, 1e3, 6e4],
        "nn.softplus": [-9.0, -8.0, -5.0, 5.0, 8.0, 15.0, 19.5, 20.5, 1e3, 6e4],
        "nn.mish": [-11.0, -10.0, -8.0, -5.0, 5.0, 8.0, 19.5, 20.5, 1e3, 6e4],
    }
    for k, op in enumerate(ACTIVATIONS):
        base = 2000 + 40 * k
        sp = special if op not in ("nn.gelu",) else [v for v in special if v != INF]
        sp_notes = ACT_NAN
        if op == "nn.gelu":
            sp_notes += (" +inf is left out: the formula gives +inf (as torch in f64), torch's f32 CPU kernel "
                         "gives NaN.")
        if op in ("nn.gelu", "nn.gelu_tanh", "nn.silu", "nn.mish"):
            sp_notes += " -inf gives NaN (-inf · 0), as in torch."
        cases += [
            act_case(op, "random_f32", base + 1, "f32", "uniform in [-4, 4).", [3, 4, 5]),
            act_case(op, "random_f16", base + 2, "f16", "uniform in [-4, 4).", [3, 8]),
            act_case(op, "random_bf16", base + 3, "bf16", "uniform in [-4, 4).", [3, 8]),
            act_case(op, "special_f32", base + 4, "f32", "NaN, ±inf, ±0.", values=sp, notes=sp_notes),
            act_case(op, "large_f32", base + 5, "f32", "large magnitudes and tails, without overflow or NaN.",
                     values=large[op]),
            act_case(op, "large_f16", base + 6, "f16", "large magnitudes and tails in the f16 range.",
                     values=large_half[op]),
            act_case(op, "large_bf16", base + 7, "bf16", "large magnitudes and tails in bf16.",
                     values=[v for v in large[op] if v not in BF16_TAIL_LEFT_OUT.get(op, ())],
                     notes=TAIL_BF16_NOTES[op] if op in TAIL_BF16_NOTES else ""),
            act_case(op, "rank6_f32", base + 8, "f32", "rank 6.", [2, 1, 3, 1, 2, 2]),
            act_case(op, "rank1_f16", base + 9, "f16", "rank 1.", [7]),
            act_case(op, "permuted_f32", base + 10, "f32", "a permuted view.", [2, 3, 4]),
            act_case(op, "transposed_f16", base + 11, "f16", "a transposed view.", [3, 5]),
            act_case(op, "near_zero_f32", base + 12, "f32", "small inputs in [-1e-3, 1e-3).", [4, 6],
                     low=-1e-3, high=1e-3),
        ]
    cases += [
        act_case("nn.leaky_relu", "slope_0_2_f32", 2061, "f32", "negative_slope 0.2.", [3, 6],
                 attributes={"negative_slope": 0.2}),
        act_case("nn.leaky_relu", "negative_slope_f32", 2062, "f32", "negative_slope -0.5 (allowed, as in torch).",
                 [3, 6], attributes={"negative_slope": -0.5}),
        act_case("nn.leaky_relu", "slope_zero_f16", 2063, "f16", "negative_slope 0: relu.", [3, 6],
                 attributes={"negative_slope": 0.0}),
        act_case("nn.leaky_relu", "slope_one_bf16", 2064, "bf16", "negative_slope 1: the identity.", [3, 6],
                 attributes={"negative_slope": 1.0}),
        act_case("nn.softplus", "beta2_threshold5_f32", 2261, "f32", "beta 2, threshold 5 (linear above x = 2.5).",
                 values=[-40.0, -5.0, -1.0, 0.0, 1.0, 2.4, 2.6, 3.0, 10.0, NAN],
                 attributes={"beta": 2.0, "threshold": 5.0}, notes=ACT_NAN),
        act_case("nn.softplus", "beta_half_f32", 2262, "f32", "beta 0.5, threshold 20 (linear above x = 40).",
                 values=[-100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 39.0, 41.0, 100.0], attributes={"beta": 0.5}),
        act_case("nn.softplus", "beta3_f16", 2263, "f16", "beta 3, threshold 4, x in [-2.5, 2.5).", [3, 6],
                 attributes={"beta": 3.0, "threshold": 4.0}, low=-2.5, high=2.5),
        act_case("nn.softplus", "threshold_bf16", 2264, "bf16", "threshold 1: linear above x = 1.", [3, 6],
                 attributes={"threshold": 1.0}),
        act_case("nn.softplus", "tail_f32", 2265, "f32", "far negative x: softplus(x) = exp(x) to f32 precision.",
                 values=TAIL_VALUES, tolerance=TAIL_TOL, notes=TAIL_NOTES),
        act_case("nn.softplus", "tail_beta2_f32", 2266, "f32", "far negative x with beta 2.",
                 values=[-1.49, -1.5, -1.51, -3.0, -5.0, -8.5, -10.0, -15.0, -25.0, -40.0, -42.0],
                 attributes={"beta": 2.0}, tolerance=TAIL_TOL, notes=TAIL_NOTES),
        act_case("nn.mish", "tail_f32", 2267, "f32", "far negative x: mish(x) = x · exp(x) to f32 precision.",
                 values=TAIL_VALUES, tolerance=TAIL_TOL, notes=TAIL_NOTES),
    ]
    return cases


def linear_case(name: str, seed: int, dtype: str, x_shape: list[int], out: int, bias: bool, description: str) -> Case:
    inp = x_shape[-1]

    def tensors(rng: Any) -> list[tuple[str, Any]]:
        t = [("x", x_input(rng, name, x_shape, dtype)), ("weight", uniform(rng, [out, inp], dtype, -1.0, 1.0))]
        return t + ([("bias", uniform(rng, [out], dtype, -1.0, 1.0))] if bias else [])

    return nn_case("nn.linear", name, seed, f"{dtype} x {x_shape}, weight [{out}, {inp}]: {description}", {}, tensors,
                   ("weight", "bias") if bias else ("weight",), lambda d: F.linear(d["x"], d["weight"], d.get("bias")),
                   "F.linear(x, weight, bias)", matmul_tol(dtype))


def embedding_case(name: str, seed: int, ids_dtype: str, dtype: str, ids_shape: list[int], num: int, dim: int,
                   description: str, ids: list[int] | None = None) -> Case:
    def tensors(rng: Any) -> list[tuple[str, Any]]:
        if ids is not None:
            i = from_list(ids, ids_dtype, ids_shape)
        elif name.startswith("transposed_"):
            i = integers(rng, ids_shape[:-2] + [ids_shape[-1], ids_shape[-2]], ids_dtype, 0, num).transpose(-2, -1)
        else:
            i = integers(rng, ids_shape, ids_dtype, 0, num)
        return [("ids", i), ("weight", uniform(rng, [num, dim], dtype))]

    return nn_case("nn.embedding", name, seed, f"{ids_dtype} ids {ids_shape}, {dtype} weight [{num}, {dim}]: "
                   f"{description}", {}, tensors, ("weight",), lambda d: F.embedding(d["ids"], d["weight"]),
                   "F.embedding(ids, weight)", EXACT, notes="A lookup: exact. Out-of-range ids are tested in Rust "
                   "(tests/reference_nn.rs), since torch raises for them.", f64=False, input_name="ids")


def conv_case(op: str, name: str, seed: int, dtype: str, x_shape: list[int], c_out: int, kernel: list[int],
              description: str, bias: bool = True, **attrs: Any) -> Case:
    groups = attrs.get("groups", 1)
    w_shape = [c_out, x_shape[1] // groups] + kernel
    fn = F.conv1d if op == "nn.conv1d" else F.conv2d
    nd = len(kernel)
    defaults = {"stride": 1 if nd == 1 else [1, 1], "padding": 0 if nd == 1 else [0, 0],
                "dilation": 1 if nd == 1 else [1, 1], "groups": 1}

    def tensors(rng: Any) -> list[tuple[str, Any]]:
        t = [("x", x_input(rng, name, x_shape, dtype)), ("weight", uniform(rng, w_shape, dtype, -1.0, 1.0))]
        return t + ([("bias", uniform(rng, [c_out], dtype, -1.0, 1.0))] if bias else [])

    def call(d: dict[str, Any]) -> Any:
        a = defaults | attrs
        return fn(d["x"], d["weight"], d.get("bias"), a["stride"], a["padding"], a["dilation"], a["groups"])

    attr_text = ", ".join(f"{k} {v}" for k, v in attrs.items()) or "defaults"
    return nn_case(op, name, seed, f"{dtype} x {x_shape}, weight {w_shape}, {attr_text}: {description}", attrs,
                   tensors, ("weight", "bias") if bias else ("weight",), call,
                   f"F.{fn.__name__}(x, weight, bias, stride, padding, dilation, groups)", matmul_tol(dtype))


def layer_cases() -> list[Case]:
    cases = [
        linear_case("2d_f32", 2401, "f32", [3, 16], 8, True, "a batch of rows."),
        linear_case("no_bias_f32", 2402, "f32", [3, 16], 8, False, "no bias."),
        linear_case("rank1_f32", 2403, "f32", [16], 5, True, "rank-1 x: out [5]."),
        linear_case("rank4_f32", 2404, "f32", [2, 3, 2, 12], 7, True, "leading dims [2, 3, 2]."),
        linear_case("rank6_f32", 2405, "f32", [2, 1, 2, 1, 2, 8], 4, True, "rank 6."),
        linear_case("in256_f32", 2406, "f32", [4, 256], 8, True, "in = 256: a longer reduction."),
        linear_case("f16", 2407, "f16", [2, 3, 64], 16, True, "f16, in = 64."),
        linear_case("no_bias_f16", 2408, "f16", [4, 64], 8, False, "f16, no bias."),
        linear_case("bf16", 2409, "bf16", [2, 3, 64], 16, True, "bf16, in = 64."),
        linear_case("in1_f32", 2410, "f32", [3, 1], 4, True, "in = 1."),
        linear_case("out1_bf16", 2411, "bf16", [5, 32], 1, True, "out = 1."),
        linear_case("permuted_f32", 2412, "f32", [2, 3, 16], 6, True, "x is a permuted view."),
        linear_case("transposed_f16", 2413, "f16", [4, 32], 8, True, "x is a transposed view."),
    ]
    cases += [
        embedding_case("ids_i64_f32", 2501, "i64", "f32", [2, 3], 10, 4, "rank-2 ids."),
        embedding_case("ids_i32_f32", 2502, "i32", "f32", [2, 3], 10, 4, "i32 ids."),
        embedding_case("rank1_i64_f16", 2503, "i64", "f16", [7], 5, 6, "rank-1 ids, f16 weight."),
        embedding_case("rank5_i32_bf16", 2504, "i32", "bf16", [2, 1, 2, 1, 2], 7, 3, "rank-5 ids: rank-6 output."),
        embedding_case("edges_i64_f32", 2505, "i64", "f32", [2, 4], 9, 3, "ids 0 and num - 1, repeated.",
                       ids=[0, 8, 8, 0, 3, 0, 8, 3]),
        embedding_case("one_row_i32_f16", 2506, "i32", "f16", [3], 1, 5, "num = 1: every id is 0.", ids=[0, 0, 0]),
        embedding_case("transposed_i64_f32", 2507, "i64", "f32", [3, 4], 11, 2, "ids are a transposed view."),
        embedding_case("wide_i64_bf16", 2508, "i64", "bf16", [4], 50, 64, "num 50, dim 64."),
    ]
    c1 = lambda *a, **k: conv_case("nn.conv1d", *a, **k)  # noqa: E731
    cases += [
        c1("basic_f32", 2601, "f32", [2, 3, 10], 4, [3], "defaults."),
        c1("no_bias_f32", 2602, "f32", [2, 3, 10], 4, [3], "no bias.", bias=False),
        c1("stride2_pad1_f32", 2603, "f32", [2, 3, 11], 4, [3], "stride and padding.", stride=2, padding=1),
        c1("dilation2_f32", 2604, "f32", [1, 2, 12], 3, [3], "dilation.", dilation=2),
        c1("groups2_f32", 2605, "f32", [2, 4, 9], 6, [3], "two groups.", groups=2),
        c1("depthwise_f32", 2606, "f32", [2, 4, 9], 8, [3], "depthwise (groups = C_in), multiplier 2.", groups=4),
        c1("k1_f32", 2607, "f32", [2, 5, 6], 3, [1], "a 1-wide kernel."),
        c1("long_k_f32", 2608, "f32", [1, 16, 20], 4, [7], "C_in 16, k 7: 112 products per output.", padding=3),
        c1("all_attrs_f16", 2609, "f16", [2, 4, 16], 6, [3], "every attribute in f16.", stride=2, padding=2,
           dilation=2, groups=2),
        c1("f16", 2610, "f16", [2, 3, 10], 4, [3], "f16."),
        c1("bf16", 2611, "bf16", [2, 3, 10], 4, [3], "bf16.", padding=1),
        c1("all_attrs_bf16", 2612, "bf16", [2, 6, 15], 3, [2], "every attribute in bf16.", stride=3, padding=1,
           dilation=3, groups=3),
        c1("output1_f32", 2613, "f32", [1, 2, 3], 2, [5], "the window fills the padded input: L_out 1.", padding=1),
        c1("permuted_f32", 2614, "f32", [2, 3, 8], 4, [3], "x is a permuted view.", padding=1),
        c1("transposed_f16", 2615, "f16", [2, 4, 7], 2, [2], "x is a transposed view."),
    ]
    c2 = lambda *a, **k: conv_case("nn.conv2d", *a, **k)  # noqa: E731
    cases += [
        c2("basic_f32", 2701, "f32", [2, 3, 6, 6], 4, [3, 3], "defaults."),
        c2("no_bias_f32", 2702, "f32", [2, 3, 6, 6], 4, [3, 3], "no bias.", bias=False),
        c2("stride_padding_f32", 2703, "f32", [1, 3, 7, 6], 4, [3, 3], "stride [2, 1], padding [1, 2].",
           stride=[2, 1], padding=[1, 2]),
        c2("dilation_f32", 2704, "f32", [1, 2, 9, 9], 3, [3, 3], "dilation [2, 3].", dilation=[2, 3]),
        c2("groups2_f32", 2705, "f32", [2, 4, 5, 5], 6, [3, 3], "two groups.", groups=2),
        c2("depthwise_f32", 2706, "f32", [2, 3, 6, 6], 3, [3, 3], "depthwise (groups = C_in = C_out).", groups=3,
           padding=[1, 1]),
        c2("depthwise_mult_f16", 2707, "f16", [1, 4, 6, 5], 8, [3, 3], "depthwise in f16, multiplier 2.", groups=4),
        c2("k1_f32", 2708, "f32", [2, 5, 4, 4], 3, [1, 1], "a 1x1 kernel."),
        c2("nonsquare_f32", 2709, "f32", [1, 2, 5, 8], 3, [2, 4], "a [2, 4] kernel, stride [1, 2].", stride=[1, 2]),
        c2("wide_f32", 2710, "f32", [1, 16, 5, 5], 4, [3, 3], "C_in 16: 144 products per output.", padding=[1, 1]),
        c2("f16", 2711, "f16", [2, 3, 6, 6], 4, [3, 3], "f16.", padding=[1, 1]),
        c2("bf16", 2712, "bf16", [2, 3, 6, 6], 4, [3, 3], "bf16.", padding=[1, 1]),
        c2("all_attrs_f16", 2713, "f16", [1, 4, 9, 8], 6, [3, 2], "every attribute in f16.", stride=[2, 3],
           padding=[1, 1], dilation=[2, 1], groups=2),
        c2("all_attrs_bf16", 2714, "bf16", [2, 6, 7, 7], 3, [2, 3], "every attribute in bf16.", stride=[1, 2],
           padding=[2, 0], dilation=[1, 2], groups=3),
        c2("output1_f32", 2715, "f32", [1, 2, 3, 2], 2, [3, 4], "the window fills the padded input: 1x1.",
           padding=[0, 1]),
        c2("permuted_f32", 2716, "f32", [2, 3, 5, 4], 4, [3, 3], "x is a permuted view.", padding=[1, 1]),
        c2("transposed_f16", 2717, "f16", [1, 2, 4, 6], 3, [2, 2], "x is a transposed view."),
    ]
    cases += pool_cases()
    cases += [
        nn_case("nn.dropout", name, seed, f"{dtype} {shape}: {description}", attrs,
                lambda rng, name=name, shape=shape, dtype=dtype, values=values: [
                    ("x", from_list(values, dtype, shape) if values else x_input(rng, name, shape, dtype))],
                None, lambda d: d["x"], "F.dropout(x, p, training=False)", EXACT,
                "Inference mode: the identity (graph-ir.md §3.3), exact.", f64=False)
        for name, seed, dtype, shape, attrs, values, description in [
            ("default_p_f32", 2901, "f32", [3, 4], {}, None, "p 0.5 (default)."),
            ("p0_f16", 2902, "f16", [2, 5], {"p": 0.0}, None, "p 0."),
            ("p09_bf16", 2903, "bf16", [2, 5], {"p": 0.9}, None, "p 0.9."),
            ("special_f32", 2904, "f32", [6], {"p": 0.25}, [NAN, INF, -INF, -0.0, 0.0, 1e30], "NaN, ±inf, ±0 kept."),
            ("permuted_f32", 2905, "f32", [2, 3, 4], {"p": 0.1}, None, "a permuted view."),
            ("rank6_f16", 2906, "f16", [1, 2, 1, 2, 1, 3], {}, None, "rank 6."),
        ]
    ]
    return cases


def pool_case(op: str, name: str, seed: int, dtype: str, shape: list[int], attrs: dict[str, Any], description: str,
              values: list[Any] | None = None, notes: str = "") -> Case:
    a = dict(attrs)
    if op == "nn.max_pool2d":
        call = lambda d: F.max_pool2d(d["x"], a["kernel_size"], a.get("stride"), a.get("padding", 0),  # noqa: E731
                                      a.get("dilation", 1))
        text, tol, f64 = "F.max_pool2d(x, kernel_size, stride, padding, dilation)", EXACT, False
        notes = ("Selects values: exact. " + notes).strip()
    elif op == "nn.avg_pool2d":
        call = lambda d: F.avg_pool2d(d["x"], a["kernel_size"], a.get("stride"), a.get("padding", 0),  # noqa: E731
                                      count_include_pad=a.get("count_include_pad", True))
        text, tol, f64 = ("F.avg_pool2d(x, kernel_size, stride, padding, count_include_pad=count_include_pad)",
                          elementwise_tol(dtype), True)
    else:
        call = lambda d: F.adaptive_avg_pool2d(d["x"], a["output_size"])  # noqa: E731
        text, tol, f64 = "F.adaptive_avg_pool2d(x, output_size)", elementwise_tol(dtype), True
    if f64 and dtype != "f32":
        notes = (notes + NN_HALF_NOTES).strip()

    def tensors(rng: Any) -> list[tuple[str, Any]]:
        return [("x", from_list(values, dtype, shape) if values is not None else x_input(rng, name, shape, dtype))]

    attr_text = ", ".join(f"{k} {v}" for k, v in attrs.items())
    return nn_case(op, name, seed, f"{dtype} {shape}, {attr_text}: {description}", attrs, tensors, None, call, text,
                   tol, notes, f64=f64)


def pool_cases() -> list[Case]:
    mp = lambda *a, **k: pool_case("nn.max_pool2d", *a, **k)  # noqa: E731
    ap = lambda *a, **k: pool_case("nn.avg_pool2d", *a, **k)  # noqa: E731
    aap = lambda *a, **k: pool_case("nn.adaptive_avg_pool2d", *a, **k)  # noqa: E731
    nan_x = [1.0, NAN, 2.0, 3.0, -1.0, 4.0,
             5.0, 6.0, -INF, 0.5, 2.0, INF,
             -2.0, -3.0, 7.0, NAN, -1.0, -5.0,
             1.5, 0.0, 8.0, -0.5, 3.0, 2.5]
    cases = [
        mp("k2_f32", 2801, "f32", [2, 3, 6, 6], {"kernel_size": [2, 2]}, "stride defaults to kernel_size."),
        mp("k3_s1_p1_f32", 2802, "f32", [1, 2, 5, 5], {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
           "padding 1: edge windows include the -inf padding."),
        mp("negative_padded_f32", 2803, "f32", [1, 2, 4, 5], {"kernel_size": [3, 3], "stride": [2, 2],
                                                            "padding": [1, 1]},
           "all inputs negative: the padding is -inf, not 0.", notes="x is uniform in [-2, -1)."),
        mp("nonsquare_f32", 2804, "f32", [1, 3, 5, 7], {"kernel_size": [2, 3], "stride": [1, 2], "padding": [1, 1]},
           "a [2, 3] window."),
        mp("dilation_f32", 2805, "f32", [1, 2, 7, 7], {"kernel_size": [3, 2], "stride": [2, 1], "dilation": [2, 3]},
           "dilation [2, 3]."),
        mp("all_padding_window_f32", 2806, "f32", [1, 2, 2, 4], {"kernel_size": [2, 2], "stride": [1, 1],
                                                                "padding": [1, 1], "dilation": [3, 1]},
           "H 2, k 2, p 1, dilation 3: the only row of windows reads rows -1 and 2, both padding, so every result is "
           "-inf.", notes="padding ≤ kernel_size / 2 does not rule out all-padding windows once dilation > 1; torch "
           "gives -inf."),
        mp("nan_f32", 2807, "f32", [1, 1, 4, 6], {"kernel_size": [2, 2]}, "a NaN in a window gives NaN; ±inf.",
           values=nan_x, notes=ACT_NAN),
        mp("nan_padded_f32", 2808, "f32", [1, 1, 4, 6], {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
           "NaN in overlapping, padded windows.", values=nan_x, notes=ACT_NAN),
        mp("f16", 2809, "f16", [2, 2, 5, 5], {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "f16."),
        mp("bf16", 2810, "bf16", [2, 2, 4, 4], {"kernel_size": [2, 2]}, "bf16."),
        mp("permuted_f32", 2811, "f32", [2, 3, 4, 4], {"kernel_size": [2, 2], "stride": [1, 1]}, "a permuted view."),
        mp("transposed_f16", 2812, "f16", [1, 2, 4, 6], {"kernel_size": [3, 2], "padding": [1, 1]},
           "a transposed view."),
        mp("k1_f32", 2813, "f32", [1, 2, 3, 3], {"kernel_size": [1, 1], "stride": [2, 2]}, "a 1x1 window, stride 2."),
        mp("neg_inf_padded_f32", 2814, "f32", [1, 1, 3, 4], {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
           "padded windows whose inputs are all -inf give -inf (not the padding value).",
           values=[-INF, -INF, 1.0, 2.0, -INF, -INF, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], notes=ACT_NAN),
    ]
    neg = cases[2]
    cases[2] = dataclasses.replace(neg, inputs=lambda rng: [("x", uniform(rng, [1, 2, 4, 5], "f32", -2.0, -1.0))])
    cases += [
        ap("k2_f32", 2851, "f32", [2, 3, 6, 6], {"kernel_size": [2, 2]}, "stride defaults to kernel_size."),
        ap("k3_s1_p1_f32", 2852, "f32", [1, 2, 5, 5], {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
           "count_include_pad true (default): edge windows divide by 9."),
        ap("k3_s1_p1_exclude_f32", 2853, "f32", [1, 2, 5, 5],
           {"kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1], "count_include_pad": False},
           "count_include_pad false: edge windows divide by the elements inside x."),
        ap("nonsquare_exclude_f32", 2854, "f32", [1, 3, 5, 7],
           {"kernel_size": [2, 3], "stride": [2, 1], "padding": [1, 1], "count_include_pad": False},
           "a [2, 3] window, count_include_pad false."),
        ap("nonsquare_include_f32", 2855, "f32", [1, 3, 5, 7],
           {"kernel_size": [2, 3], "stride": [2, 1], "padding": [1, 1], "count_include_pad": True},
           "a [2, 3] window, count_include_pad true."),
        ap("stride_gt_kernel_f32", 2856, "f32", [1, 2, 8, 7], {"kernel_size": [2, 2], "stride": [3, 3]},
           "stride 3 > kernel 2: windows skip elements."),
        ap("f16", 2857, "f16", [2, 2, 5, 5], {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]},
           "f16, count_include_pad true."),
        ap("exclude_f16", 2858, "f16", [2, 2, 5, 5],
           {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1], "count_include_pad": False},
           "f16, count_include_pad false."),
        ap("bf16", 2859, "bf16", [2, 2, 4, 6], {"kernel_size": [2, 3], "padding": [1, 1]}, "bf16."),
        ap("large_window_f32", 2860, "f32", [1, 2, 8, 8], {"kernel_size": [8, 8]}, "one 8x8 window: a global mean."),
        ap("permuted_f32", 2861, "f32", [2, 3, 4, 4], {"kernel_size": [2, 2], "stride": [1, 1]}, "a permuted view."),
        ap("transposed_f16", 2862, "f16", [1, 2, 4, 6], {"kernel_size": [3, 2], "padding": [1, 1],
                                                        "count_include_pad": False}, "a transposed view."),
    ]
    cases += [
        aap("divisible_f32", 2951, "f32", [1, 2, 8, 6], {"output_size": [4, 3]}, "sizes divide: 2x2 cells."),
        aap("overlapping_f32", 2952, "f32", [2, 3, 7, 5], {"output_size": [3, 2]},
            "7 -> 3 and 5 -> 2: cells overlap (rows 0-2, 2-4, 4-6; columns 0-2, 2-4)."),
        aap("primes_f32", 2953, "f32", [1, 2, 11, 13], {"output_size": [4, 5]}, "11 -> 4 and 13 -> 5."),
        aap("global_f32", 2954, "f32", [2, 3, 5, 4], {"output_size": [1, 1]}, "[1, 1]: a global mean."),
        aap("upsample_f32", 2955, "f32", [1, 2, 3, 2], {"output_size": [5, 4]},
            "output larger than the input: cells repeat elements."),
        aap("same_size_f32", 2956, "f32", [1, 2, 3, 4], {"output_size": [3, 4]}, "the identity."),
        aap("f16", 2957, "f16", [2, 2, 7, 5], {"output_size": [3, 2]}, "f16, overlapping cells."),
        aap("bf16", 2958, "bf16", [2, 2, 9, 6], {"output_size": [4, 4]}, "bf16, 9 -> 4, 6 -> 4."),
        aap("long_f16", 2959, "f16", [1, 2, 64, 64], {"output_size": [1, 2]}, "f16, cells of 64x32 values."),
        aap("permuted_f32", 2960, "f32", [2, 3, 5, 4], {"output_size": [2, 3]}, "a permuted view."),
        aap("transposed_f16", 2961, "f16", [1, 2, 6, 5], {"output_size": [4, 3]}, "a transposed view."),
    ]
    return cases


def norm_case(op: str, name: str, seed: int, dtype: str, shape: list[int], attrs: dict[str, Any],
              params: tuple[str, ...], description: str, low: float = -2.0, high: float = 2.0,
              param_shape: list[int] | None = None, notes: str = "") -> Case:
    """A normalization case. `params` lists the present ones (catalog order); `running_var` is
    positive, `weight` in [0.5, 1.5), `bias` and `running_mean` around the input's range."""
    eps = attrs.get("eps", 1e-5)
    if op in ("nn.batch_norm", "nn.group_norm"):
        pshape = [shape[1]]
    else:
        ns = attrs.get("normalized_shape")
        pshape = list(ns) if ns is not None else list(param_shape or [])
    mid = (low + high) / 2.0

    def tensors(rng: Any) -> list[tuple[str, Any]]:
        t = [("x", x_input(rng, name, shape, dtype, low, high))]
        for p in params:
            if p == "running_mean":
                t.append((p, uniform(rng, pshape, dtype, mid - 0.5, mid + 0.5)))
            elif p == "running_var":
                t.append((p, uniform(rng, pshape, dtype, 0.5, 2.0)))
            elif p == "weight":
                t.append((p, uniform(rng, pshape, dtype, 0.5, 1.5)))
            else:
                t.append((p, uniform(rng, pshape, dtype, -1.0, 1.0)))
        return t

    def call(d: dict[str, Any]) -> Any:
        x, w, b = d["x"], d.get("weight"), d.get("bias")
        if op == "nn.batch_norm":
            return F.batch_norm(x, d["running_mean"], d["running_var"], w, b, training=False, eps=eps)
        if op == "nn.layer_norm":
            return F.layer_norm(x, pshape, w, b, eps)
        if op == "nn.group_norm":
            return F.group_norm(x, attrs["num_groups"], w, b, eps)
        return F.rms_norm(x, pshape, w, eps)

    text = {
        "nn.batch_norm": "F.batch_norm(x, running_mean, running_var, weight, bias, training=False, eps=eps)",
        "nn.layer_norm": "F.layer_norm(x, normalized_shape, weight, bias, eps)",
        "nn.group_norm": "F.group_norm(x, num_groups, weight, bias, eps)",
        "nn.rms_norm": "F.rms_norm(x, normalized_shape, weight, eps)",
    }[op]
    half = NN_HALF_NOTES if dtype != "f32" else ""
    present = ", ".join(params) if params else "no params"
    return nn_case(op, name, seed, f"{dtype} {shape}, {present}: {description}", attrs, tensors, params, call, text,
                   matmul_tol(dtype), (notes + half).strip())


LARGE_MEAN_NOTES = (
    "x has a large mean and a small spread: a one-pass variance E[x²] - E[x]² in f32 misses the tolerance here "
    "(about 2.5 times the allowed error at mean 100 ± 1), the two-pass form meets it. At mean 1e4 ± 1 even torch's "
    "own f32 kernel misses it (the f32 mean is off by an ulp of 1e4), so the f32 case stays at 100."
)


def norm_cases() -> list[Case]:
    bn = lambda *a, **k: norm_case("nn.batch_norm", *a, **k)  # noqa: E731
    all4 = ("running_mean", "running_var", "weight", "bias")
    stats = ("running_mean", "running_var")
    cases = [
        bn("rank4_f32", 3001, "f32", [2, 3, 4, 4], {}, all4, "every param."),
        bn("rank2_f32", 3002, "f32", [4, 5], {}, all4, "rank 2: [N, C]."),
        bn("rank3_f32", 3003, "f32", [2, 3, 6], {}, all4, "rank 3."),
        bn("rank6_f32", 3004, "f32", [2, 3, 1, 2, 1, 2], {}, all4, "rank 6."),
        bn("no_weight_no_bias_f32", 3005, "f32", [2, 3, 4], {}, stats, "running statistics only."),
        bn("no_bias_f32", 3006, "f32", [2, 3, 4], {}, stats + ("weight",), "no bias."),
        bn("no_weight_f32", 3007, "f32", [2, 3, 4], {}, stats + ("bias",), "no weight."),
        bn("eps_f32", 3008, "f32", [2, 4, 3], {"eps": 0.1}, all4, "eps 0.1: inside the square root."),
        bn("f16", 3009, "f16", [2, 3, 4, 4], {}, all4, "f16."),
        bn("bf16", 3010, "bf16", [2, 3, 4, 4], {}, all4, "bf16."),
        bn("large_mean_f32", 3011, "f32", [2, 3, 4], {}, all4, "x and running_mean near 1000.", low=999.0,
           high=1001.0),
        bn("permuted_f32", 3012, "f32", [2, 3, 2, 4], {}, all4, "a permuted view."),
        bn("transposed_f16", 3013, "f16", [2, 3, 5], {}, stats, "a transposed view, no weight and bias."),
    ]
    ln = lambda *a, **k: norm_case("nn.layer_norm", *a, **k)  # noqa: E731
    wb = ("weight", "bias")
    cases += [
        ln("last_dim_f32", 3101, "f32", [2, 3, 8], {"normalized_shape": [8]}, wb, "the last dim."),
        ln("two_dims_f32", 3102, "f32", [2, 3, 4], {"normalized_shape": [3, 4]}, wb, "the last two dims."),
        ln("all_dims_f32", 3103, "f32", [2, 3, 4], {"normalized_shape": [2, 3, 4]}, wb, "every dim."),
        ln("rank1_f32", 3104, "f32", [16], {"normalized_shape": [16]}, wb, "rank 1."),
        ln("rank6_f32", 3105, "f32", [2, 1, 2, 1, 3, 4], {"normalized_shape": [1, 3, 4]}, wb, "rank 6, three dims."),
        ln("no_weight_no_bias_f32", 3106, "f32", [3, 8], {"normalized_shape": [8]}, (), "no params."),
        ln("no_bias_f32", 3107, "f32", [3, 8], {"normalized_shape": [8]}, ("weight",), "no bias."),
        ln("no_weight_f32", 3108, "f32", [3, 8], {"normalized_shape": [8]}, ("bias",), "no weight."),
        ln("inferred_shape_f32", 3109, "f32", [2, 3, 4], {}, wb, "normalized_shape left out: weight's shape [3, 4].",
           param_shape=[3, 4]),
        ln("eps_f32", 3110, "f32", [3, 8], {"normalized_shape": [8], "eps": 0.5}, wb, "eps 0.5.", low=-0.5,
           high=0.5),
        ln("long_row_f32", 3111, "f32", [2, 1024], {"normalized_shape": [1024]}, wb, "rows of 1024."),
        ln("large_mean_f32", 3112, "f32", [2, 64], {"normalized_shape": [64]}, wb, "x near 100, spread ±1.",
           low=99.0, high=101.0, notes=LARGE_MEAN_NOTES),
        ln("f16", 3113, "f16", [2, 3, 16], {"normalized_shape": [16]}, wb, "f16."),
        ln("bf16", 3114, "bf16", [2, 3, 16], {"normalized_shape": [3, 16]}, wb, "bf16, two dims."),
        ln("long_row_f16", 3115, "f16", [2, 1024], {"normalized_shape": [1024]}, wb, "f16 rows of 1024."),
        ln("large_mean_f16", 3116, "f16", [2, 64], {"normalized_shape": [64]}, wb, "f16 x near 500, spread ±4.",
           low=496.0, high=504.0, notes=LARGE_MEAN_NOTES),
        ln("large_f32", 3117, "f32", [2, 16], {"normalized_shape": [16]}, wb, "x in [-1e4, 1e4).", low=-1e4,
           high=1e4),
        ln("permuted_f32", 3118, "f32", [2, 3, 4], {"normalized_shape": [4]}, wb, "a permuted view."),
        ln("transposed_f16", 3119, "f16", [4, 6], {"normalized_shape": [6]}, ("weight",), "a transposed view."),
    ]
    gn = lambda *a, **k: norm_case("nn.group_norm", *a, **k)  # noqa: E731
    cases += [
        gn("rank4_f32", 3201, "f32", [2, 6, 3, 3], {"num_groups": 3}, wb, "3 groups of 2 channels."),
        gn("one_group_f32", 3202, "f32", [2, 4, 3, 2], {"num_groups": 1}, wb, "one group: every channel together."),
        gn("per_channel_f32", 3203, "f32", [2, 4, 3, 2], {"num_groups": 4}, wb, "num_groups = C."),
        gn("rank2_f32", 3204, "f32", [3, 6], {"num_groups": 2}, wb, "rank 2: no spatial dims."),
        gn("rank3_f32", 3205, "f32", [2, 4, 5], {"num_groups": 2}, wb, "rank 3."),
        gn("rank6_f32", 3206, "f32", [2, 4, 1, 2, 2, 3], {"num_groups": 2}, wb, "rank 6."),
        gn("no_weight_no_bias_f32", 3207, "f32", [2, 6, 4], {"num_groups": 3}, (), "no params."),
        gn("no_bias_f32", 3208, "f32", [2, 6, 4], {"num_groups": 3}, ("weight",), "no bias."),
        gn("no_weight_f32", 3209, "f32", [2, 6, 4], {"num_groups": 3}, ("bias",), "no weight."),
        gn("eps_f32", 3210, "f32", [2, 4, 3], {"num_groups": 2, "eps": 0.1}, wb, "eps 0.1.", low=-0.5, high=0.5),
        gn("large_mean_f32", 3211, "f32", [2, 4, 16], {"num_groups": 2}, wb, "x near 100, spread ±1.", low=99.0,
           high=101.0, notes=LARGE_MEAN_NOTES),
        gn("f16", 3212, "f16", [2, 6, 3, 3], {"num_groups": 3}, wb, "f16."),
        gn("bf16", 3213, "bf16", [2, 6, 3, 3], {"num_groups": 2}, wb, "bf16."),
        gn("wide_f16", 3214, "f16", [1, 32, 8, 8], {"num_groups": 8}, wb, "f16, 8 groups of 256 values."),
        gn("permuted_f32", 3215, "f32", [2, 4, 3, 2], {"num_groups": 2}, wb, "a permuted view."),
        gn("transposed_f16", 3216, "f16", [2, 4, 3, 5], {"num_groups": 4}, ("bias",), "a transposed view."),
    ]
    rn = lambda *a, **k: norm_case("nn.rms_norm", *a, **k)  # noqa: E731
    w = ("weight",)
    cases += [
        rn("last_dim_f32", 3301, "f32", [2, 3, 8], {"normalized_shape": [8], "eps": 1e-6}, w, "the last dim."),
        rn("two_dims_f32", 3302, "f32", [2, 3, 4], {"normalized_shape": [3, 4], "eps": 1e-5}, w, "two dims."),
        rn("all_dims_f32", 3303, "f32", [2, 3, 4], {"normalized_shape": [2, 3, 4], "eps": 1e-6}, w, "every dim."),
        rn("rank1_f32", 3304, "f32", [16], {"normalized_shape": [16], "eps": 1e-6}, w, "rank 1."),
        rn("rank6_f32", 3305, "f32", [1, 2, 1, 2, 3, 4], {"normalized_shape": [4], "eps": 1e-6}, w, "rank 6."),
        rn("no_weight_f32", 3306, "f32", [3, 8], {"normalized_shape": [8], "eps": 1e-6}, (), "no weight."),
        rn("inferred_shape_f32", 3307, "f32", [2, 3, 4], {"eps": 1e-6}, w,
           "normalized_shape left out: weight's shape [4].", param_shape=[4]),
        rn("eps_dominates_f32", 3308, "f32", [3, 8], {"normalized_shape": [8], "eps": 1e-2}, w,
           "x in [-0.01, 0.01): eps is as large as mean(x²).", low=-0.01, high=0.01),
        rn("long_row_f32", 3309, "f32", [2, 1024], {"normalized_shape": [1024], "eps": 1e-6}, w, "rows of 1024."),
        rn("large_f32", 3310, "f32", [2, 16], {"normalized_shape": [16], "eps": 1e-6}, w, "x in [-1e4, 1e4).",
           low=-1e4, high=1e4),
        rn("large_mean_f32", 3311, "f32", [2, 64], {"normalized_shape": [64], "eps": 1e-6}, w,
           "x near 1e4, spread ±1.", low=9999.0, high=10001.0),
        rn("f16", 3312, "f16", [2, 3, 16], {"normalized_shape": [16], "eps": 1e-5}, w, "f16."),
        rn("bf16", 3313, "bf16", [2, 3, 16], {"normalized_shape": [3, 16], "eps": 1e-5}, w, "bf16, two dims."),
        rn("long_row_f16", 3314, "f16", [2, 1024], {"normalized_shape": [1024], "eps": 1e-6}, w, "f16 rows of 1024."),
        rn("large_f16", 3315, "f16", [2, 64], {"normalized_shape": [64], "eps": 1e-6}, w,
           "f16 x in [-200, 200): mean(x²) is far above the f16 range in f16 arithmetic.", low=-200.0, high=200.0),
        rn("permuted_f32", 3316, "f32", [2, 3, 4], {"normalized_shape": [4], "eps": 1e-6}, w, "a permuted view."),
        rn("transposed_bf16", 3317, "bf16", [4, 6], {"normalized_shape": [6], "eps": 1e-6}, (), "a transposed view."),
    ]
    return cases


def nn_cases() -> list[Case]:
    return activation_cases() + layer_cases() + norm_cases()


def build_cases() -> list[Case]:
    cases = elementwise_cases() + matmul_cases()
    cases += shape_cases() + indexing_cases() + creation_cases() + reduction_cases()
    cases += nn_cases()
    seed = 400
    for src in DTYPE_NAMES:
        for dst in DTYPE_NAMES:
            seed += 1
            cases.append(cast_case(src, dst, seed))
    return cases


# ---------------------------------------------------------------------------------------------
# Transformer ops and model-scale matmuls: op sidecar schema version 3 (docs/testing-strategy.md
# §3.11). Expected values come from the reference functions of graph-ir.md §3.4.1 (`rope_reference`)
# and §3.4.2 (`attention_reference`) in f64 on the inputs in the dtype under test, rounded once. A
# schema 3 case may store per-element scale tensors `scale_<output>` (the `M` of §2's sum-relative
# class) and per-output tolerances (`output_tolerances`, the exact cache ports of attention). Every
# case runs PyTorch's own f32 computation and checks it against its tolerance, plus the assertions
# §3.11 names (band counts, the f32-angle miss, the sliding-window edge, ...). Measured values that
# are deterministic (computed in f64, or with correctly rounded f32 operations) go into `notes`;
# platform-dependent ones (PyTorch's f32 kernels) only into `--report`.

def sum_relative(rtol: float) -> dict[str, Any]:
    """§2's sum-relative class: |actual - expected| <= rtol * |expected| + atol * M, M = scale_out."""
    return {"exact": False, "atol": 1e-5, "rtol": rtol, "scale": "scale_out"}


ROPE_F32_TOL = F32_ELEMENTWISE
ROPE_HALF_TOL = sum_relative(1e-2)
MATMUL_SUM_TOL = sum_relative(1e-3)


def attention_tol(dtype: str) -> dict[str, Any]:
    return sum_relative(1e-3 if dtype == "f32" else 1e-2)


def rope_tol(dtype: str) -> dict[str, Any]:
    return ROPE_F32_TOL if dtype == "f32" else ROPE_HALF_TOL


def tol_fraction(actual: Any, expected: Any, tol: dict[str, Any], m: Any = None) -> float:
    """The worst element's error as a fraction of what the tolerance allows (> 1: the tolerance is
    missed). NaN must meet NaN and an infinity the same infinity (§3.2); those count as 0 or inf."""
    a, e = actual.double(), expected.double()
    nan_e = torch.isnan(e)
    if bool((torch.isnan(a) != nan_e).any()):
        return math.inf
    inf_e = torch.isinf(e)
    if bool((inf_e & (a != e)).any()):
        return math.inf
    ok = ~(nan_e | inf_e)
    if not bool(ok.any()):
        return 0.0
    a, e = a[ok], e[ok]
    scale = m.double()[ok] if m is not None else torch.ones_like(e)
    allowed = tol["atol"] * scale + tol["rtol"] * e.abs()
    err = (a - e).abs()
    frac = torch.where(err == 0, torch.zeros_like(err), err / allowed)
    return float(frac.max())


def fmt(v: float) -> str:
    """Measured values in notes: two significant digits, so they are stable under tiny changes."""
    return f"{v:.2g}"


def normal(rng: Any, shape: list[int], dtype: str, sigma: float = 1.0) -> Any:
    """Standard normal values (clipped to ±3, times sigma), rounded once to `dtype`. Values below
    2^-13 in magnitude become 0, so neither they nor their f16 cache copies are subnormal."""
    v = np.clip(rng.standard_normal(size=shape), -3.0, 3.0) * sigma
    v[np.abs(v) < 2.0**-13] = 0.0
    return torch.from_numpy(v).to(torch_dtype(dtype))


@dataclasses.dataclass
class Built:
    """What a schema 3 case writes: inputs (then params), expected outputs, scale tensors, and the
    measured values for `notes` (deterministic) and for `--report` (PyTorch's own f32 result)."""

    inputs: list[tuple[str, Any]]
    outputs: list[tuple[str, Any]]
    scales: list[tuple[str, Any]]
    notes: str = ""
    report: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(frozen=True)
class Case3:
    op: str
    name: str
    description: str
    seed: int
    attributes: dict[str, Any]
    build: Callable[[Any], Built]
    reference_text: str
    tolerance: dict[str, Any]
    output_tolerances: dict[str, Any] = dataclasses.field(default_factory=dict)
    params: tuple[str, ...] | None = None
    notes: str = ""


def require_native(case: str, frac: float, what: str = "PyTorch's f32 computation") -> str:
    if not frac <= 1.0:
        raise SystemExit(f"{case}: {what} misses the tolerance ({frac:.3g} of it)")
    return f"{what}: worst element at {frac:.3g} of the tolerance"


# --- transformer.rope (graph-ir.md §3.4.1) ---------------------------------------------------


def rope_omega(rotary_dim: int, theta: float, scaling: str = "none", factor: float | None = None,
               low_freq_factor: float | None = None, high_freq_factor: float | None = None,
               original_max_position: int | None = None, freq_factors: Any = None) -> Any:
    """Steps 1-2 of §3.4.1 in f64, exactly as `rope_reference` writes them; `freq_factors` (the
    param) is read as f32 values."""
    r = rotary_dim
    inv = 1.0 / theta ** (torch.arange(0, r, 2, dtype=torch.float64) / r)
    if freq_factors is not None:
        inv = inv / freq_factors.to(torch.float32).to(torch.float64)
    if scaling == "linear":
        inv = inv / factor
    elif scaling == "ntk_by_parts":
        wl = 2 * math.pi / inv
        s = (original_max_position / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
        inv = torch.where(wl < original_max_position / high_freq_factor, inv,
                          torch.where(wl > original_max_position / low_freq_factor, inv / factor,
                                      (1 - s) * inv / factor + s * inv))
    return inv


def ntk_by_parts_bands(rotary_dim: int, theta: float, low_freq_factor: float, high_freq_factor: float,
                 original_max_position: int) -> tuple[int, int, int]:
    """(high, medium, low) frequency counts of `ntk_by_parts` scaling, with transformers' strict bounds."""
    inv = 1.0 / theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
    wl = 2 * math.pi / inv
    high = int((wl < original_max_position / high_freq_factor).sum())
    low = int((wl > original_max_position / low_freq_factor).sum())
    return high, rotary_dim // 2 - high - low, low


def rope_table(positions: Any, omega: Any) -> tuple[Any, Any]:
    """Step 3: the f32 table (as f64 values), [pb, 1, seq, R/2]."""
    ang = positions.to(torch.float64)[:, None, :, None] * omega
    return torch.cos(ang).to(torch.float32).to(torch.float64), torch.sin(ang).to(torch.float32).to(torch.float64)


def rope_rotate(x: Any, cos: Any, sin: Any, style: str, rotary_dim: int) -> tuple[Any, Any]:
    """The rotation of §3.4.1 in the precision of `x` (f64 for the reference, f32 for PyTorch's own
    computation), and the per-element M = |first product| + |second product| (0 where passed through)."""
    r = rotary_dim
    xr, xp = x[..., :r], x[..., r:]
    if style == "rotate_half":
        a, b = xr[..., : r // 2], xr[..., r // 2:]
    else:
        a, b = xr[..., 0::2], xr[..., 1::2]
    ra, rb = a * cos - b * sin, b * cos + a * sin
    ma, mb = (a * cos).abs() + (b * sin).abs(), (b * cos).abs() + (a * sin).abs()

    def join(u: Any, w: Any) -> Any:
        return torch.cat([u, w], -1) if style == "rotate_half" else torch.stack([u, w], -1).flatten(-2)

    return torch.cat([join(ra, rb), xp], -1), torch.cat([join(ma, mb), torch.zeros_like(xp)], -1)


def rope_reference(x: Any, positions: Any, style: str, theta: float, rotary_dim: int | None = None,
                   omega: Any = None, **scaling: Any) -> tuple[Any, Any]:
    """graph-ir.md §3.4.1's `rope_reference`: the result in x's dtype and M (f64). `omega` replaces
    steps 1-2 (for the generator's own comparisons)."""
    r = rotary_dim or x.shape[-1]
    if omega is None:
        omega = rope_omega(r, theta, **scaling)
    cos, sin = rope_table(positions, omega)
    out, m = rope_rotate(x.to(torch.float64), cos, sin, style, r)
    return out.to(x.dtype), m


def rope_native(x: Any, positions: Any, style: str, r: int, omega: Any) -> Any:
    """PyTorch's f32 computation: transformers' formula (`q * cos + rotate_half(q) * sin`, or its
    interleaved form) in f32 with the f32 table from f64, rounded to x's dtype."""
    cos, sin = rope_table(positions, omega)
    out, _ = rope_rotate(x.to(torch.float32), cos.float(), sin.float(), style, r)
    return out.to(x.dtype)


def rope_f32_angle(x: Any, positions: Any, style: str, r: int, omega: Any) -> Any:
    """transformers-style f32 angle: phi = f32(f32(p) * f32(omega)) (the product of transformers'
    f32 `inv_freq` and f32 positions), then cos and sin of that angle (in f64, rounded to f32, so
    only the angle's error shows), then the reference rotation."""
    ang = (positions.to(torch.float32)[:, None, :, None] * omega.to(torch.float32)).to(torch.float64)
    cos, sin = torch.cos(ang).float().double(), torch.sin(ang).float().double()
    out, _ = rope_rotate(x.to(torch.float64), cos, sin, style, r)
    return out.to(x.dtype)


def llama31_converter_factors(head_dim: int = 128, theta: float = 500000.0, factor: float = 8.0,
                              low_freq_factor: float = 1.0, high_freq_factor: float = 4.0,
                              old_context_len: int = 8192, native_pow: bool = False) -> Any:
    """`rope_freqs.weight` as llama.cpp's converter computes it for Llama 3.1 (`LlamaModel`'s
    `generate_extra_tensors`, in f32 with PyTorch). The one platform-dependent step, the f32 `pow`, is
    modeled as the f64 pow rounded once to f32 (`native_pow` uses PyTorch's own f32 pow instead)."""
    exps = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    powf = theta ** exps if native_pow else (theta ** exps.double()).float()
    freqs = 1.0 / powf
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    rope_factors: list[Any] = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            rope_factors.append(1)
        elif wavelen > low_freq_wavelen:
            rope_factors.append(factor)
        else:
            smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            rope_factors.append(1 / ((1 - smooth) / factor + smooth))
    return torch.tensor(rope_factors, dtype=torch.float32)


LLAMA31 = {"scaling": "ntk_by_parts", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
           "original_max_position": 8192}
LARGE_POSITIONS = [0, 1, 4095, 8191, 131071, 2**31 - 1]
ROPE_REFERENCE_TEXT = ("rope_reference(x, positions, style, theta, rotary_dim, scaling, factor, low_freq_factor, "
                       "high_freq_factor, original_max_position, freq_factors) (graph-ir.md §3.4.1)")
ROPE_NOTES = (
    "Expected out is graph-ir.md §3.4.1's rope_reference: frequencies and angles in f64, the cos/sin table "
    "rounded once to f32, the rotation in f64 on x, rounded once to x's dtype. PyTorch's f32 rotation with "
    "that table meets the tolerance (checked by the generator)."
)
ROPE_HALF_NOTES = (
    " f16/bf16: sum-relative tolerance, scale_out is M = |first product| + |second product| of each "
    "element's rotation (out[i] = a*c - b*s: |a*c| + |b*s|; out[i + R/2] = b*c + a*s: |b*c| + |a*s|), 0 for "
    "passed-through features."
)


def rope_case(name: str, seed: int, dtype: str, style: str, theta: float, x_shape: list[int],
              positions: list[list[int]] | None, description: str, rotary_dim: int | None = None,
              pos_dtype: str = "i64", scaling: dict[str, Any] | None = None, factors: Any = None,
              check: Callable[[dict[str, Any]], str] | None = None, notes: str = "") -> Case3:
    """A `transformer.rope` case. `positions` None: [1, seq] = 0 … seq-1. `factors`: the param
    `freq_factors` (an f32 tensor). `check` gets the computed values and returns notes text."""
    head_dim = x_shape[-1]
    r = rotary_dim or head_dim
    scaling = scaling or {}
    attrs: dict[str, Any] = {"style": style, "theta": float(theta)}
    if rotary_dim is not None:
        attrs["rotary_dim"] = rotary_dim
    attrs |= {k: (float(v) if isinstance(v, float) else v) for k, v in scaling.items()}
    tol = rope_tol(dtype)
    pos_values = positions if positions is not None else [list(range(x_shape[2]))]

    def build(rng: Any) -> Built:
        x = normal(rng, x_shape, dtype)
        pos = from_list(pos_values, pos_dtype)
        omega = rope_omega(r, theta, freq_factors=factors, **scaling)
        out, m = rope_reference(x, pos, style, theta, r, omega=omega)
        if r < head_dim and not torch.equal(out[..., r:].view(torch.int16 if dtype != "f32" else torch.int32),
                                            x[..., r:].view(torch.int16 if dtype != "f32" else torch.int32)):
            raise SystemExit(f"transformer.rope/{name}: passed-through features differ from x's bits")
        native = rope_native(x, pos, style, r, omega)
        mm = m if dtype != "f32" else None
        report = [require_native(f"transformer.rope/{name}", tol_fraction(native, out, tol, mm))]
        text = ""
        if r < head_dim:
            text += f" Features {r}..{head_dim - 1} pass through: they equal x's bits (checked by the generator); compare them exactly."
        if check is not None:
            text += check({"x": x, "positions": pos, "out": out, "m": m, "omega": omega, "r": r, "tol": tol,
                           "style": style, "theta": theta, "dtype": dtype, "factors": factors})
        inputs = [("x", x), ("positions", pos)] + ([("freq_factors", factors)] if factors is not None else [])
        scales = [("scale_out", m.to(torch.float32))] if dtype != "f32" else []
        return Built(inputs, [("out", out)], scales, text, report)

    rest = ROPE_NOTES + (ROPE_HALF_NOTES if dtype != "f32" else "") + (" " + notes if notes else "")
    return Case3(op="transformer.rope", name=name, description=description, seed=seed, attributes=attrs, build=build,
                 reference_text=ROPE_REFERENCE_TEXT, tolerance=tol, params=("freq_factors",) if factors is not None else (),
                 notes=rest)


def f32_angle_check(must_miss: bool) -> Callable[[dict[str, Any]], str]:
    """Records how far the transformers-style f32 angle misses the f32 tolerance at each position
    >= 4,095 (and asserts it misses there when `must_miss`, §3.11)."""

    def check(v: dict[str, Any]) -> str:
        x, pos, out, r = v["x"], v["positions"], v["out"], v["r"]
        style = v["style"]
        approx = rope_f32_angle(x, pos, style, r, v["omega"])
        parts = []
        for t, p in enumerate(pos[0].tolist()):
            frac = tol_fraction(approx[..., t, :], out[..., t, :], ROPE_F32_TOL)
            if p >= 4095:
                if must_miss and not frac > 1.0:
                    raise SystemExit(f"transformer.rope: the f32 angle meets the tolerance at position {p} ({frac:.3g})")
                parts.append(f"{p}: {fmt(frac)}x")
            elif frac > 1.0:
                parts.append(f"{p}: {fmt(frac)}x")
        return (" A transformers-style f32 angle (f32(f32(p) * f32(omega)), cos and sin of it rounded to f32) misses "
                "the f32 tolerance by (worst element / allowed error, per position): " + ", ".join(parts) + ".")

    return check


def joined(style: str, u: Any) -> Any:
    """A per-pair tensor [..., R/2] spread to both features of each pair, in `style`'s layout."""
    return torch.cat([u, u], -1) if style == "rotate_half" else torch.stack([u, u], -1).flatten(-2)


def ntk_by_parts_band_check(theta: float, rotary_dim: int, expected: tuple[int, int, int] | None,
                      **scaling: Any) -> Callable[[dict[str, Any]], str]:
    """Asserts that `ntk_by_parts` scaling hits all three bands (exactly `expected`, if given)."""

    def check(v: dict[str, Any]) -> str:
        bands = ntk_by_parts_bands(rotary_dim, theta, scaling["low_freq_factor"], scaling["high_freq_factor"],
                             scaling["original_max_position"])
        if (expected is not None and bands != expected) or min(bands) == 0:
            raise SystemExit(f"transformer.rope: ntk_by_parts bands {bands}, expected {expected or 'all non-empty'}")
        return (f" ntk_by_parts bands (checked by the generator): {bands[0]} high-frequency (unscaled), {bands[1]} medium "
                f"(interpolated), {bands[2]} low-frequency (divided by factor).")

    return check


def llama31_factor_check(v: dict[str, Any]) -> str:
    """freq_factors from llama.cpp's converter vs `ntk_by_parts` scaling with the same parameters (§3.11):
    their frequencies agree to about f32 rounding, and where the two results differ beyond the
    tolerance, the factors' angle difference p * |omega_ff - omega_ntk_by_parts| explains it."""
    x, pos, out, r, style, tol, theta = v["x"], v["positions"], v["out"], v["r"], v["style"], v["tol"], v["theta"]
    half = v["dtype"] != "f32"
    omega_ff = v["omega"]
    omega_nbp = rope_omega(r, theta, **LLAMA31)
    rel = float(((omega_ff / omega_nbp) - 1).abs().max())
    if not rel <= 2.0**-22:
        raise SystemExit(f"transformer.rope: converter factors differ from ntk_by_parts by {rel:.3g} relative")
    native = llama31_converter_factors(native_pow=True)
    ulps = int(((native.view(torch.int32) - v["factors"].view(torch.int32)).abs()).max())
    if ulps > 2:
        raise SystemExit(f"transformer.rope: PyTorch's own f32 pow changes the converter's factors by {ulps} ulp")
    l3, _ = rope_reference(x, pos, style, theta, r, omega=omega_nbp)
    m = v["m"]
    allowed = tol["atol"] * (m if half else 1.0) + tol["rtol"] * out.double().abs()
    dphi = (pos.to(torch.float64)[:, None, :, None] * (omega_ff - omega_nbp).abs())
    xr = x.double()[..., :r]
    a, b = (xr[..., : r // 2], xr[..., r // 2:]) if style == "rotate_half" else (xr[..., 0::2], xr[..., 1::2])
    bound = torch.cat([joined(style, (a.abs() + b.abs()) * dphi), torch.zeros_like(x.double()[..., r:])], -1)
    diff = (out.double() - l3.double()).abs()
    if bool((diff > bound + allowed).any()):
        raise SystemExit("transformer.rope: freq_factors and ntk_by_parts differ beyond the factors' angle difference")
    parts = [f"{p}: {fmt(tol_fraction(out[..., t, :], l3[..., t, :], tol, m[..., t, :] if half else None))}"
             for t, p in enumerate(pos[0].tolist())]
    text = (f" The factors are llama.cpp's converter's for Llama 3.1 (computed by the generator in f32; the f32 pow "
            f"modeled as the f64 pow rounded once). omega = inv / freq_factors matches the f64 ntk_by_parts frequencies to "
            f"{fmt(rel)} relative; the result differs from ntk_by_parts scaling on the same x by (fraction of the tolerance, "
            f"per position) " + ", ".join(parts) + ", which the factors' f32 rounding explains (checked by the "
            "generator: every difference is within p * |omega_ff - omega_ntk_by_parts| * (|a| + |b|) plus the tolerance).")
    if half:
        omega_h = rope_omega(r, theta, freq_factors=v["factors"].to(torch.float16))
        rounded, _ = rope_reference(x, pos, style, theta, r, omega=omega_h)
        frac = tol_fraction(rounded, out, tol, m)
        if not frac > 1.0:
            raise SystemExit(f"transformer.rope: factors rounded to f16 meet the tolerance ({frac:.3g})")
        text += (f" Factors rounded to f16 before use (instead of being read as f32) miss the tolerance by "
                 f"{fmt(frac)}x (checked by the generator: they must miss).")
    return text


def rope_cases() -> list[Case3]:
    cases: list[Case3] = []
    seed = 5000
    # Basic cases: both styles, head_dim 2, 8 and 64, theta 10000 and 500000, in f32, f16 and bf16;
    # x [2, 3, 5, head_dim], positions [1, 5] = 0 … 4 (broadcast over the batch).
    for dtype in FLOATS:
        for style in ("rotate_half", "interleaved"):
            for head_dim in (2, 8, 64):
                for theta, tname in ((10000.0, "10k"), (500000.0, "500k")):
                    seed += 1
                    cases.append(rope_case(
                        f"{style}_d{head_dim}_theta{tname}_{dtype}", seed, dtype, style, theta, [2, 3, 5, head_dim], None,
                        f"{dtype} {style}, head_dim {head_dim}, theta {theta:g}, positions [1, 5] = 0..4 broadcast over batch 2."))
    # rotary_dim < head_dim (partial rotary, as in Phi-3).
    for name, dtype, style in (("partial_rotate_half_f32", "f32", "rotate_half"), ("partial_interleaved_f32", "f32", "interleaved"),
                               ("partial_rotate_half_bf16", "bf16", "rotate_half"), ("partial_interleaved_f16", "f16", "interleaved")):
        seed += 1
        cases.append(rope_case(name, seed, dtype, style, 10000.0, [1, 2, 6, 32], [[0, 1, 2, 3, 9, 40]],
                               f"{dtype} {style}, rotary_dim 12 of head_dim 32: features 12..31 pass through unchanged.",
                               rotary_dim=12))
    # Positions: per batch row, non-consecutive, repeated, 0.
    cases += [
        rope_case("positions_rows_rotate_half_f32", 5101, "f32", "rotate_half", 10000.0, [2, 2, 6, 16],
                  [[0, 3, 3, 17, 5, 100], [9, 0, 2, 2, 511, 40]],
                  "positions [2, 6]: a different row per batch entry, non-consecutive, repeated, 0 (i64)."),
        rope_case("positions_rows_interleaved_f32", 5102, "f32", "interleaved", 500000.0, [2, 2, 6, 16],
                  [[7, 7, 0, 1, 1000, 2], [0, 0, 0, 65, 64, 3]],
                  "positions [2, 6] as i32: a different row per batch entry, non-consecutive, repeated, 0.", pos_dtype="i32"),
        rope_case("positions_shared_noncons_rotate_half_f32", 5103, "f32", "rotate_half", 10000.0, [2, 2, 6, 16],
                  [[5, 5, 0, 12, 1000, 3]],
                  "positions [1, 6] broadcast over batch 2: non-consecutive, repeated, 0."),
    ]
    # Large positions: the f64 table holds where an f32 angle doesn't (§3.11).
    for name, seed_, style, theta, head_dim, pos_dtype, must in (
            ("large_positions_rotate_half_f32", 5111, "rotate_half", 10000.0, 64, "i64", True),
            ("large_positions_interleaved_f32", 5112, "interleaved", 10000.0, 64, "i32", True),
            ("large_positions_theta500k_rotate_half_f32", 5113, "rotate_half", 500000.0, 128, "i64", False)):
        cases.append(rope_case(
            name, seed_, "f32", style, theta, [1, 2, 6, head_dim], [LARGE_POSITIONS],
            f"f32 {style}, theta {theta:g}, head_dim {head_dim}, positions {LARGE_POSITIONS} ({pos_dtype}): angles up to 2^31 - 1.",
            pos_dtype=pos_dtype, check=f32_angle_check(must)))
    # Scaling.
    cases.append(rope_case(
        "linear_factor4_rotate_half_f32", 5121, "f32", "rotate_half", 10000.0, [1, 2, 5, 64], [[0, 1, 17, 4095, 16383]],
        "f32 rotate_half, linear scaling with factor 4 (omega = inv / 4), positions up to 16383.",
        scaling={"scaling": "linear", "factor": 4.0}, check=f32_angle_check(False)))
    llama31_positions = [[0, 1, 8191, 8192, 32768, 131071]]
    for name, seed_, style in (("ntk_by_parts_llama31_rotate_half_f32", 5122, "rotate_half"), ("ntk_by_parts_llama31_interleaved_f32", 5123, "interleaved")):
        band = ntk_by_parts_band_check(500000.0, 128, (29, 6, 29), **LLAMA31)
        angle = f32_angle_check(False)
        cases.append(rope_case(
            name, seed_, "f32", style, 500000.0, [1, 2, 6, 128], llama31_positions,
            f"f32 {style}, ntk_by_parts scaling with Llama 3.1's parameters (factor 8, low_freq_factor 1, high_freq_factor 4, "
            "original_max_position 8192, theta 500000, head_dim 128), positions beyond original_max_position up to 131071.",
            scaling=LLAMA31, check=lambda v, band=band, angle=angle: band(v) + angle(v)))
    small = {"scaling": "ntk_by_parts", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position": 64}
    for name, seed_, dtype in (("ntk_by_parts_small_rotate_half_f32", 5124, "f32"), ("ntk_by_parts_small_rotate_half_f16", 5125, "f16")):
        cases.append(rope_case(
            name, seed_, dtype, "rotate_half", 10000.0, [1, 2, 6, 16], [[0, 1, 30, 63, 64, 500]],
            f"{dtype} rotate_half, ntk_by_parts scaling with original_max_position 64 and head_dim 16 (factor 8, low 1, high 4, "
            "theta 10000): every band with small tensors, positions beyond original_max_position.",
            scaling=small, check=ntk_by_parts_band_check(10000.0, 16, None, **small)))
    # freq_factors (scaling "none").
    ff = llama31_converter_factors()
    for name, seed_, dtype, style in (("freq_factors_llama31_rotate_half_f32", 5131, "f32", "rotate_half"),
                                      ("freq_factors_llama31_interleaved_f32", 5132, "f32", "interleaved"),
                                      ("freq_factors_llama31_rotate_half_f16", 5133, "f16", "rotate_half")):
        cases.append(rope_case(
            name, seed_, dtype, style, 500000.0, [1, 2, 6, 128], [LARGE_POSITIONS],
            f"{dtype} {style}, freq_factors of llama.cpp's converter for Llama 3.1 (theta 500000, head_dim 128, factor 8, "
            f"low 1, high 4, original_max_position 8192) as an f32 param, positions {LARGE_POSITIONS}.",
            factors=ff, check=llama31_factor_check))
    cases.append(rope_case(
        "freq_factors_partial_interleaved_f32", 5134, "f32", "interleaved", 10000.0, [1, 2, 5, 16], [[0, 3, 100, 777, 4095]],
        "f32 interleaved, arbitrary positive freq_factors [0.75, 1, 2.5, 7.3, 13, 1.1] with rotary_dim 12 of head_dim 16.",
        rotary_dim=12, factors=from_list([0.75, 1.0, 2.5, 7.3, 13.0, 1.1], "f32")))
    return cases


# --- transformer.attention (graph-ir.md §3.4.2) ----------------------------------------------

# The cache ports' expected values. Tensor names are unique per file (§3.2), and the inputs already
# are `k_cache` and `v_cache`, so the outputs are `new_k_cache` and `new_v_cache` (as the updated
# running statistics of §3.6 are `new_running_mean` and `new_running_var`); they are the op's output
# ports `k_cache` and `v_cache`, in port order.
NEW_K_CACHE = "new_k_cache"
NEW_V_CACHE = "new_v_cache"


def attention_reference(q: Any, k: Any, v: Any, mask: str, window: int | None = None, scale: float | None = None,
                        softcap: float | None = None, past: int | None = None, k_cache: Any = None,
                        v_cache: Any = None) -> dict[str, Any]:
    """graph-ir.md §3.4.2's `attention_reference`, plus M = sum_j p_j |V_j| (f64) and what the
    generator's checks need (the attended K and V, the mask, the raw scores)."""
    s = q.shape[2]
    scale = q.shape[3] ** -0.5 if scale is None else scale
    if k_cache is not None:
        k_cache, v_cache = k_cache.clone(), v_cache.clone()
        k_cache[:, :, past:past + s] = k.to(k_cache.dtype)
        v_cache[:, :, past:past + s] = v.to(v_cache.dtype)
        kk, vv, t = k_cache[:, :, :past + s], v_cache[:, :, :past + s], past + torch.arange(s)
    else:
        kk, vv, t = k, v, torch.arange(s)
    g = q.shape[1] // kk.shape[1]
    k64 = kk.to(torch.float64).repeat_interleave(g, dim=1)
    v64 = vv.to(torch.float64).repeat_interleave(g, dim=1)
    raw = (q.to(torch.float64) @ k64.transpose(-1, -2)) * scale
    z = softcap * torch.tanh(raw / softcap) if softcap is not None else raw
    j = torch.arange(kk.shape[2])
    allowed = torch.ones(s, kk.shape[2], dtype=torch.bool)
    if mask in ("causal", "sliding"):
        allowed = j[None, :] <= t[:, None]
    if mask == "sliding":
        allowed &= (t[:, None] - j[None, :]) < window
    p = torch.softmax(z.masked_fill(~allowed, float("-inf")), -1)
    return {"out": (p @ v64).to(q.dtype), "k_cache": k_cache, "v_cache": v_cache, "m": p @ v64.abs(),
            "K": kk, "V": vv, "allowed": allowed, "raw": raw, "scale": scale}


def attention_native(q: Any, kk: Any, vv: Any, allowed: Any, scale: float, softcap: float | None) -> Any:
    """PyTorch's f32 computation: F.scaled_dot_product_attention with enable_gqa=True, or the eager
    form with the tanh softcap; K and V as attended (in the cache dtype), all converted to f32."""
    qf, kf, vf = q.float(), kk.float(), vv.float()
    if softcap is None:
        out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=allowed, scale=scale, enable_gqa=True)
    else:
        g = q.shape[1] // kk.shape[1]
        kr, vr = kf.repeat_interleave(g, dim=1), vf.repeat_interleave(g, dim=1)
        z = (qf @ kr.transpose(-1, -2)) * scale
        z = softcap * torch.tanh(z / softcap)
        out = torch.softmax(z.masked_fill(~allowed, float("-inf")), -1) @ vr
    return out.to(q.dtype)


ATTENTION_REFERENCE_TEXT = "attention_reference(q, k, v, mask, window, scale, softcap, past, k_cache, v_cache) (graph-ir.md §3.4.2)"
ATTENTION_NOTES = (
    "Expected out is graph-ir.md §3.4.2's attention_reference in f64 on the inputs, rounded once to q's dtype; "
    "sum-relative tolerance with scale_out = M = sum_j p_j |V_j| (the reference's probabilities, the values as "
    "attended, after rounding to the cache dtype). PyTorch's f32 computation meets it (checked by the generator)."
)
CACHE_NOTES = (
    " With the cache: the inputs' cache positions [past, max_ctx) hold NaN, so a node that reads a position before "
    "writing it, or reads beyond past + seq, gets NaN; new_k_cache and new_v_cache are the k_cache and v_cache "
    "output ports (in port order; renamed because tensor names are unique per file), compared exactly: the new "
    "tokens rounded once to the cache dtype at [past, past + seq), every other position unchanged (NaN included)."
)
EXACT_TOL = {"exact": True, "atol": 0.0, "rtol": 0.0}


def attention_case(name: str, seed: int, dtype: str, description: str, *, n_heads: int, n_kv_heads: int, seq: int,
                   mask: str, batch: int = 1, head_dim: int = 16, v_dim: int | None = None, kv_seq: int | None = None,
                   window: int | None = None, scale: float | None = None, softcap: float | None = None,
                   cache: dict[str, Any] | None = None, big_value_key: int | None = None,
                   checks: tuple[str, ...] = ()) -> Case3:
    """A `transformer.attention` case. `cache`: {"past", "max_ctx", "dtype", "past_dtype"}.
    `big_value_key`: the key whose values are set to ±30 (the sliding-window edge). `checks`:
    "edge" (a window one too wide misses), "wide" (equals causal), "softcap" (tanh saturates)."""
    v_dim = v_dim or head_dim
    kv_seq = kv_seq or seq
    attrs: dict[str, Any] = {"mask": mask}
    if window is not None:
        attrs["window"] = window
    if scale is not None:
        attrs["scale"] = float(scale)
    if softcap is not None:
        attrs["softcap"] = float(softcap)
    tol = attention_tol(dtype)

    def build(rng: Any) -> Built:
        q = normal(rng, [batch, n_heads, seq, head_dim], dtype)
        k = normal(rng, [batch, n_kv_heads, kv_seq, head_dim], dtype)
        v = normal(rng, [batch, n_kv_heads, kv_seq, v_dim], dtype)
        inputs = [("q", q), ("k", k), ("v", v)]
        kw: dict[str, Any] = {}
        if cache is not None:
            past, max_ctx, cdt = cache["past"], cache["max_ctx"], cache["dtype"]
            kc = normal(rng, [batch, n_kv_heads, max_ctx, head_dim], cdt)
            vc = normal(rng, [batch, n_kv_heads, max_ctx, v_dim], cdt)
            kc[:, :, past:] = float("nan")
            vc[:, :, past:] = float("nan")
            if big_value_key is not None:
                big = torch.from_numpy(np.where(rng.random(size=[batch, n_kv_heads, v_dim]) < 0.5, -30.0, 30.0))
                if big_value_key < past:
                    vc[:, :, big_value_key] = big.to(vc.dtype)
                else:
                    v[:, :, big_value_key - past] = big.to(v.dtype)
            pst = from_list([past], cache.get("past_dtype", "i64"))
            inputs += [("k_cache", kc), ("v_cache", vc), ("past", pst)]
            kw = {"past": past, "k_cache": kc, "v_cache": vc}
        elif big_value_key is not None:
            big = torch.from_numpy(np.where(rng.random(size=[batch, n_kv_heads, v_dim]) < 0.5, -30.0, 30.0))
            v[:, :, big_value_key] = big.to(v.dtype)
        ref = attention_reference(q, k, v, mask, window, scale, softcap, **kw)
        out, m = ref["out"], ref["m"]
        native = attention_native(q, ref["K"], ref["V"], ref["allowed"], ref["scale"], softcap)
        report = [require_native(f"transformer.attention/{name}", tol_fraction(native, out, tol, m))]
        text = ""
        if "edge" in checks:
            wide = attention_reference(q, k, v, mask, window + 1, scale, softcap, **kw)["out"]
            frac = tol_fraction(wide, out, tol, m)
            if not frac > 1.0:
                raise SystemExit(f"transformer.attention/{name}: window + 1 meets the tolerance ({frac:.3g})")
            text += (f" Key {big_value_key} holds values ±30, just outside the window of row t_i = {big_value_key + window}; "
                     f"a window one too wide misses the tolerance by {fmt(frac)}x (checked by the generator).")
        if "wide" in checks:
            causal = attention_reference(q, k, v, "causal", None, scale, softcap, **kw)["out"]
            if not torch.equal(causal, out):
                raise SystemExit(f"transformer.attention/{name}: a window >= seq differs from causal")
            text += " The expected out equals causal's bit for bit (checked by the generator)."
        if "softcap" in checks:
            sat = float((ref["raw"].abs() / softcap).masked_fill(~ref["allowed"], 0.0).max())
            if not sat >= 2.0:
                raise SystemExit(f"transformer.attention/{name}: tanh doesn't saturate (max |z| / softcap {sat:.3g})")
            text += (f" The largest allowed |scale * q.k| is {fmt(sat)}x softcap (tanh(2) = 0.96: saturated; checked "
                     "by the generator to be >= 2).")
        outputs = [("out", out)]
        if cache is not None:
            outputs += [(NEW_K_CACHE, ref["k_cache"]), (NEW_V_CACHE, ref["v_cache"])]
        return Built(inputs, outputs, [("scale_out", m.to(torch.float32))], text, report)

    return Case3(op="transformer.attention", name=name, description=description, seed=seed, attributes=attrs,
                 build=build, reference_text=ATTENTION_REFERENCE_TEXT, tolerance=tol,
                 output_tolerances={NEW_K_CACHE: EXACT_TOL, NEW_V_CACHE: EXACT_TOL} if cache is not None else {},
                 notes=ATTENTION_NOTES + (CACHE_NOTES if cache is not None else ""))


def attention_cases() -> list[Case3]:
    cases: list[Case3] = []
    seed = 6000
    # Basic cases, in f32, f16 and bf16: each head ratio (causal), each mask kind without the cache
    # (on 8/2), prefill and decode with the cache. The cache dtype is f16, bf16 for bf16 q/k/v.
    for dtype in FLOATS:
        cdt = "bf16" if dtype == "bf16" else "f16"
        basic = [
            ("causal_mha", dict(n_heads=4, n_kv_heads=4, seq=7, mask="causal"), "4 query and 4 key/value heads (MHA), causal, seq 7"),
            ("causal_gqa8x2", dict(n_heads=8, n_kv_heads=2, seq=7, mask="causal"), "8/2 heads (GQA, 4 per group), causal, seq 7"),
            ("causal_gqa6x3", dict(n_heads=6, n_kv_heads=3, seq=7, mask="causal"), "6/3 heads (GQA, 2 per group), causal, seq 7"),
            ("causal_mqa", dict(n_heads=4, n_kv_heads=1, seq=7, mask="causal"), "4/1 heads (MQA), causal, seq 7"),
            ("cross_gqa8x2", dict(n_heads=8, n_kv_heads=2, seq=5, kv_seq=9, mask="none"),
             "8/2 heads, mask none with seq 5 and kv_seq 9 (cross-attention)"),
            ("sliding3_gqa8x2", dict(n_heads=8, n_kv_heads=2, seq=7, mask="sliding", window=3),
             "8/2 heads, sliding window 3, seq 7"),
            ("cache_prefill", dict(n_heads=8, n_kv_heads=2, seq=6, mask="causal", cache={"past": 0, "max_ctx": 10, "dtype": cdt}),
             f"8/2 heads, {cdt} cache, prefill: past 0, seq 6, max_ctx 10"),
            ("cache_decode", dict(n_heads=8, n_kv_heads=2, seq=1, mask="causal",
                                  cache={"past": 7, "max_ctx": 12, "dtype": cdt, "past_dtype": "i32"}),
             f"8/2 heads, {cdt} cache, decode: past 7 (i32), seq 1, max_ctx 12"),
        ]
        for stem, kw, desc in basic:
            seed += 1
            cases.append(attention_case(f"{stem}_{dtype}", seed, dtype, f"{dtype} q/k/v, head_dim 16: {desc}.", **kw))
    f16c = {"dtype": "f16"}
    cases += [
        attention_case("sliding1_f32", 6101, "f32", "f32, 4/2 heads, sliding window 1: each row attends only to itself.",
                       n_heads=4, n_kv_heads=2, seq=6, mask="sliding", window=1),
        attention_case("sliding_wide_f32", 6102, "f32", "f32, 4/2 heads, sliding window 9 >= seq 6: equal to causal.",
                       n_heads=4, n_kv_heads=2, seq=6, mask="sliding", window=9, checks=("wide",)),
        attention_case("sliding_edge_f32", 6103, "f32",
                       "f32, 4/2 heads, seq 12, sliding window 4 without the cache: row 7 attends keys 4..7, key 3 holds values ±30.",
                       n_heads=4, n_kv_heads=2, seq=12, mask="sliding", window=4, big_value_key=3, checks=("edge",)),
        attention_case("cache_sliding_edge_f32", 6104, "f32",
                       "f32 q/k/v, f16 cache, 4/2 heads, past 9, seq 3, max_ctx 16, sliding window 5: row 0 (t = 9) attends "
                       "keys 5..9; key 4 (in the cache) holds values ±30.",
                       n_heads=4, n_kv_heads=2, seq=3, mask="sliding", window=5,
                       cache={"past": 9, "max_ctx": 16} | f16c, big_value_key=4, checks=("edge",)),
        attention_case("cache_chunked_f32", 6105, "f32", "f32 q/k/v, f16 cache, 6/3 heads, chunked prefill: past 5, seq 4, max_ctx 16.",
                       n_heads=6, n_kv_heads=3, seq=4, mask="causal", cache={"past": 5, "max_ctx": 16} | f16c),
        attention_case("cache_last_position_f32", 6106, "f32",
                       "f32 q/k/v, f16 cache, 4/1 heads, head_dim 64, decode at the last fitting position: past 63, seq 1, max_ctx 64.",
                       n_heads=4, n_kv_heads=1, seq=1, head_dim=64, mask="causal", cache={"past": 63, "max_ctx": 64} | f16c),
        attention_case("cache_fill_f32", 6107, "f32",
                       "f32 q/k/v, f16 cache, 4/2 heads, chunked prefill that fills the cache: past 5, seq 3, max_ctx 8.",
                       n_heads=4, n_kv_heads=2, seq=3, mask="causal", cache={"past": 5, "max_ctx": 8} | f16c),
        attention_case("cache_f32cache_f32", 6108, "f32", "f32 q/k/v with an f32 cache, 8/2 heads: past 4, seq 3, max_ctx 12.",
                       n_heads=8, n_kv_heads=2, seq=3, mask="causal", cache={"past": 4, "max_ctx": 12, "dtype": "f32"}),
        attention_case("cache_bf16cache_f16", 6109, "f16", "f16 q/k/v with a bf16 cache, 8/2 heads: past 4, seq 3, max_ctx 12.",
                       n_heads=8, n_kv_heads=2, seq=3, mask="causal", cache={"past": 4, "max_ctx": 12, "dtype": "bf16"}),
        attention_case("softcap50_scale6_f32", 6110, "f32",
                       "f32, 4/2 heads, head_dim 64, seq 16, causal, scale 6, softcap 50 (scores up to several times the cap).",
                       n_heads=4, n_kv_heads=2, seq=16, head_dim=64, mask="causal", scale=6.0, softcap=50.0, checks=("softcap",)),
        attention_case("softcap5_sliding_f32", 6111, "f32",
                       "f32, 6/3 heads, head_dim 32, seq 10, sliding window 4, scale 1, softcap 5 (Gemma 2's combination).",
                       n_heads=6, n_kv_heads=3, seq=10, head_dim=32, mask="sliding", window=4, scale=1.0, softcap=5.0,
                       checks=("softcap",)),
        attention_case("vdim_cross_f32", 6112, "f32", "f32, 4/2 heads, head_dim 16, v_dim 24, mask none, seq 3, kv_seq 8.",
                       n_heads=4, n_kv_heads=2, seq=3, kv_seq=8, v_dim=24, mask="none"),
        attention_case("cache_vdim_f32", 6113, "f32", "f32 q/k/v, f16 cache, 4/2 heads, head_dim 16, v_dim 8: past 3, seq 2, max_ctx 8.",
                       n_heads=4, n_kv_heads=2, seq=2, v_dim=8, mask="causal", cache={"past": 3, "max_ctx": 8} | f16c),
        attention_case("batch2_causal_f32", 6114, "f32", "f32, batch 2, 6/2 heads, causal, seq 5.",
                       batch=2, n_heads=6, n_kv_heads=2, seq=5, mask="causal"),
        attention_case("cache_batch2_f32", 6115, "f32", "f32 q/k/v, f16 cache, batch 2 (one past for both rows), 4/2 heads: past 4, seq 2, max_ctx 8.",
                       batch=2, n_heads=4, n_kv_heads=2, seq=2, mask="causal", cache={"past": 4, "max_ctx": 8} | f16c),
        attention_case("cache_none_f32", 6116, "f32", "f32 q/k/v, f16 cache, 4/4 heads, mask none with the cache: past 3, seq 2, max_ctx 8.",
                       n_heads=4, n_kv_heads=4, seq=2, mask="none", cache={"past": 3, "max_ctx": 8} | f16c),
        attention_case("large_head_dim_f32", 6117, "f32", "f32, 4/1 heads, head_dim 64, 64 keys, causal.",
                       n_heads=4, n_kv_heads=1, seq=64, head_dim=64, mask="causal"),
    ]
    return cases


# --- Model-scale core.matmul / nn.linear (§3.11) ---------------------------------------------

MATMUL_SUM_NOTES = (
    "Model scale (k >= 1024): expected out is the product in f64, rounded once to f32; sum-relative tolerance with "
    "scale_out = M = sum_j |a_j * b_j| over each element's dot product{bias} (testing-strategy.md §2). PyTorch's f32 "
    "result meets it (checked by the generator)."
)


def big_matmul_case(name: str, seed: int, lhs: list[int], rhs: list[int], description: str) -> Case3:
    def build(rng: Any) -> Built:
        a, b = uniform(rng, lhs, "f32", -1.0, 1.0), uniform(rng, rhs, "f32", -1.0, 1.0)
        out = (a.double() @ b.double()).float()
        m = a.double().abs() @ b.double().abs()
        report = [require_native(f"core.matmul/{name}", tol_fraction(a @ b, out, MATMUL_SUM_TOL, m))]
        return Built([("a", a), ("b", b)], [("out", out)], [("scale_out", m.float())], "", report)

    return Case3(op="core.matmul", name=name, description=description, seed=seed, attributes={}, build=build,
                 reference_text="torch.matmul(a.double(), b.double()).to(a.dtype)", tolerance=MATMUL_SUM_TOL,
                 notes=MATMUL_SUM_NOTES.format(bias=""))


def big_linear_case(name: str, seed: int, x_shape: list[int], out_features: int, description: str) -> Case3:
    def build(rng: Any) -> Built:
        x = uniform(rng, x_shape, "f32", -1.0, 1.0)
        w = uniform(rng, [out_features, x_shape[-1]], "f32", -1.0, 1.0)
        bias = uniform(rng, [out_features], "f32", -1.0, 1.0)
        out = F.linear(x.double(), w.double(), bias.double()).float()
        m = x.double().abs() @ w.double().abs().T + bias.double().abs()
        report = [require_native(f"nn.linear/{name}", tol_fraction(F.linear(x, w, bias), out, MATMUL_SUM_TOL, m))]
        return Built([("x", x), ("weight", w), ("bias", bias)], [("out", out)], [("scale_out", m.float())], "", report)

    return Case3(op="nn.linear", name=name, description=description, seed=seed, attributes={}, build=build,
                 reference_text="F.linear(x, weight, bias) in f64, rounded once to the dtype", tolerance=MATMUL_SUM_TOL,
                 params=("weight", "bias"), notes=MATMUL_SUM_NOTES.format(bias=", plus |bias|"))


def model_scale_cases() -> list[Case3]:
    return [
        big_matmul_case("model_scale_k4096_f32", 7001, [1, 4096], [4096, 16],
                        "f32 [1, 4096] @ [4096, 16]: k = 4096, a decode-step projection."),
        big_matmul_case("model_scale_k1024_f32", 7002, [8, 1024], [1024, 24], "f32 [8, 1024] @ [1024, 24]: k = 1024."),
        big_linear_case("model_scale_k2048_f32", 7003, [4, 2048], 16, "f32 x [4, 2048], weight [16, 2048] with bias: k = 2048."),
    ]


def schema3_cases() -> list[Case3]:
    return rope_cases() + attention_cases() + model_scale_cases()


# ---------------------------------------------------------------------------------------------
# Writing.

DTYPE_OF = {}  # filled lazily: torch dtype -> Polypous dtype name


def dtype_name(t: Any) -> str:
    if not DTYPE_OF:
        DTYPE_OF.update({torch_dtype(n): n for n in DTYPE_NAMES})
    return DTYPE_OF[t.dtype]


def pinned_versions() -> dict[str, str]:
    pins = {}
    with open(REQUIREMENTS, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line.strip())
            if m:
                pins[m.group(1).lower()] = m.group(2)
    return pins


def installed_versions() -> dict[str, str]:
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
    }


def version_problems() -> list[str]:
    have = installed_versions()
    problems = []
    if have["python"] != PYTHON:
        problems.append(f"Python {have['python']} is running, the fixtures are generated with Python {PYTHON}")
    # Only the packages these generators use and record (requirements.txt also pins gen_quant.py's
    # and gen_gguf.py's gguf and its dependencies).
    pins = pinned_versions()
    return problems + [f"{name} {have[name]} is installed, requirements.txt pins {pins.get(name)}" for name in ("torch", "safetensors", "numpy") if pins.get(name) != have[name]]


# The canonical positive quiet NaN of each float dtype, as its bit pattern in the signed integer
# type of the same width (docs/testing-strategy.md §3.2, #254).
CANONICAL_NAN_BITS = {"float32": ("int32", 0x7FC00000), "float16": ("int16", 0x7E00),
                      "bfloat16": ("int16", 0x7FC0), "float64": ("int64", 0x7FF8000000000000)}


def canonical_nans(t: Any) -> Any:
    """`t` with every NaN replaced by the canonical quiet NaN of its dtype, set by bit pattern so the
    stored bytes don't depend on the CPU kernel that produced the NaN. Other tensors are returned as they are."""
    if not t.is_floating_point():
        return t
    int_name, bits = CANONICAL_NAN_BITS[str(t.dtype).removeprefix("torch.")]
    out = t.contiguous().clone()
    out.view(getattr(torch, int_name))[out.isnan()] = bits
    return out


def write_case(case: Case, out_dir: str, versions: dict[str, str]) -> None:
    rng = np.random.Generator(np.random.PCG64(case.seed))
    inputs = [(n, t.contiguous().clone()) for n, t in case.inputs(rng)]
    outputs = [(n, t.contiguous().clone()) for n, t in case.reference([t for _, t in inputs])]
    check_native(case, [t for _, t in inputs], outputs)
    outputs = [(n, canonical_nans(t)) for n, t in outputs]
    for n, t in inputs + outputs:
        if t.is_floating_point():
            d = t.double()
            if ((d != 0) & (d.abs() < torch.finfo(t.dtype).tiny)).any():
                raise SystemExit(f"{case.op}/{case.name}: tensor {n} has subnormal values (see F32_MIN_NORMAL)")
    names = [n for n, _ in inputs + outputs]
    if len(set(names)) != len(names):
        raise SystemExit(f"{case.op}/{case.name}: tensor names are not unique: {names}")
    # No metadata: nothing machine- or time-dependent ends up in the file.
    blob = safetensors.torch.save(dict(inputs + outputs), metadata=None)

    def entries(tensors: list[tuple[str, Any]]) -> list[dict[str, Any]]:
        return [{"name": n, "dtype": dtype_name(t), "shape": list(t.shape)} for n, t in tensors]

    param_names = case.params or ()
    names = [n for n, _ in inputs]
    if param_names and names[len(names) - len(param_names):] != list(param_names):
        raise SystemExit(f"{case.op}/{case.name}: params {param_names} must follow the inputs, in order")
    sidecar = {
        "schema_version": fixturelib.SCHEMA_VERSION,
        "op": case.op,
        "case": case.name,
        "description": case.description,
        "attributes": case.attributes,
        "inputs": entries([(n, t) for n, t in inputs if n not in param_names]),
    }
    if case.params is not None:
        sidecar["params"] = entries([(n, t) for n, t in inputs if n in param_names])
    sidecar |= {
        "outputs": entries(outputs),
        "tolerance": case.tolerance,
        "reference": case.reference_text,
        "notes": case.notes,
        "seed": case.seed,
        "generator": GENERATOR,
        "versions": versions,
    }
    op_dir = os.path.join(out_dir, case.op)
    os.makedirs(op_dir, exist_ok=True)
    with open(os.path.join(op_dir, case.name + ".safetensors"), "wb") as f:
        f.write(blob)
    with open(os.path.join(op_dir, case.name + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(fixturelib.canonical_json(sidecar))


def write_case3(case: Case3, out_dir: str, versions: dict[str, str], report: list[str] | None = None) -> None:
    """A schema 3 case (docs/testing-strategy.md §3.11): §3.2's sidecar with `schema_version` 3 and
    `output_tolerances` after `tolerance`; the scale tensors are stored but listed nowhere else."""
    rng = np.random.Generator(np.random.PCG64(case.seed))
    built = case.build(rng)
    inputs = [(n, t.contiguous().clone()) for n, t in built.inputs]
    outputs = [(n, canonical_nans(t)) for n, t in built.outputs]
    scales = [(n, canonical_nans(t)) for n, t in built.scales]
    for n, t in inputs + outputs + scales:
        if t.is_floating_point():
            d = t.double()
            if ((d != 0) & (d.abs() < torch.finfo(t.dtype).tiny)).any():
                raise SystemExit(f"{case.op}/{case.name}: tensor {n} has subnormal values (see F32_MIN_NORMAL)")
    names = [n for n, _ in inputs + outputs + scales]
    if len(set(names)) != len(names):
        raise SystemExit(f"{case.op}/{case.name}: tensor names are not unique: {names}")
    tolerances = {n: case.output_tolerances.get(n, case.tolerance) for n, _ in outputs}
    if set(case.output_tolerances) - set(tolerances):
        raise SystemExit(f"{case.op}/{case.name}: output_tolerances names no output")
    scale_names = {n for n, _ in scales}
    used = {tol["scale"] for tol in tolerances.values() if "scale" in tol}
    if used != scale_names or any("scale" in tol and tol["scale"] != "scale_" + n for n, tol in tolerances.items()):
        raise SystemExit(f"{case.op}/{case.name}: scale tensors {sorted(scale_names)} don't match the tolerances")
    blob = safetensors.torch.save(dict(inputs + outputs + scales), metadata=None)

    def entries(tensors: list[tuple[str, Any]]) -> list[dict[str, Any]]:
        return [{"name": n, "dtype": dtype_name(t), "shape": list(t.shape)} for n, t in tensors]

    param_names = case.params or ()
    input_names = [n for n, _ in inputs]
    if param_names and input_names[len(input_names) - len(param_names):] != list(param_names):
        raise SystemExit(f"{case.op}/{case.name}: params {param_names} must follow the inputs, in order")
    sidecar = {
        "schema_version": fixturelib.OP_SCHEMA3_VERSION,
        "op": case.op,
        "case": case.name,
        "description": case.description,
        "attributes": case.attributes,
        "inputs": entries([(n, t) for n, t in inputs if n not in param_names]),
    }
    if case.params is not None:
        sidecar["params"] = entries([(n, t) for n, t in inputs if n in param_names])
    sidecar |= {
        "outputs": entries(outputs),
        "tolerance": case.tolerance,
        "output_tolerances": case.output_tolerances,
        "reference": case.reference_text,
        "notes": case.notes + built.notes,
        "seed": case.seed,
        "generator": GENERATOR,
        "versions": versions,
    }
    op_dir = os.path.join(out_dir, case.op)
    os.makedirs(op_dir, exist_ok=True)
    with open(os.path.join(op_dir, case.name + ".safetensors"), "wb") as f:
        f.write(blob)
    with open(os.path.join(op_dir, case.name + ".json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(fixturelib.canonical_json(sidecar))
    if report is not None:
        report += [f"{case.op}/{case.name}: {line}" for line in built.report]
        if built.notes:
            report.append(f"{case.op}/{case.name}: notes:{built.notes}")


def remove_stale(out_dir: str) -> None:
    """Deletes earlier fixture files (only `.json` and `.safetensors`), so removed cases go away."""
    for rel in fixturelib.list_files(out_dir):
        if rel.endswith((".json", ".safetensors")):
            os.remove(os.path.join(out_dir, rel))
    for dirpath, _, _ in sorted(os.walk(out_dir), reverse=True):
        if dirpath != out_dir and not os.listdir(dirpath):
            os.rmdir(dirpath)


def generate(out_dir: str, report: list[str] | None = None) -> int:
    cases = build_cases()
    cases3 = schema3_cases()
    keys = [(c.op, c.name) for c in cases] + [(c.op, c.name) for c in cases3]
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate case names")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    versions = installed_versions()
    for case in cases:
        write_case(case, out_dir, versions)
    for case3 in cases3:
        write_case3(case3, out_dir, versions, report)
    return len(keys)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/ops)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="generate with versions other than the pinned ones (never for committed fixtures)",
    )
    parser.add_argument("--report", action="store_true",
                        help="print the schema 3 cases' measured values (PyTorch's f32 error as a fraction of the tolerance, the generator's assertions)")
    args = parser.parse_args(argv)
    if IMPORT_ERROR is not None:
        print(f"error: {IMPORT_ERROR}. Install tools/reference/requirements.txt (docs/dev-environment.md).", file=sys.stderr)
        return 2
    mismatch = version_problems()
    if mismatch and not args.allow_version_mismatch:
        for line in mismatch:
            print(f"error: {line}", file=sys.stderr)
        return 2
    report: list[str] | None = [] if args.report else None
    if not args.check:
        remove_stale(args.out)
        n = generate(args.out, report)
        print(f"wrote {n} cases to {args.out}")
        for line in report or ():
            print(line)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        n = generate(tmp, report)
        problems = fixturelib.compare_trees(args.out, tmp)
    for line in report or ():
        print(line)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s); run python {GENERATOR} and commit the result", file=sys.stderr)
        return 1
    print(f"ok: {n} cases match {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
