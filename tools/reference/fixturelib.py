"""Shared helpers for reference fixtures: layout, sidecar schema, safetensors headers, tree checks.

Standard library only (Python 3.12+), so CI and the unit tests can use it without PyTorch.
The layout and the sidecar schema are specified in docs/testing-strategy.md §3.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from typing import Any

SCHEMA_VERSION = 1
# Op sidecar schema version 3 (docs/testing-strategy.md §3.11): the transformer ops and the model-scale
# matmul cases, with `output_tolerances` and per-element `scale` tensors. Versions 1 and 2 are unchanged.
OP_SCHEMA3_VERSION = 3

# Polypous dtype name -> (safetensors dtype, element size in bytes).
DTYPES: dict[str, tuple[str, int]] = {
    "f32": ("F32", 4),
    "f16": ("F16", 2),
    "bf16": ("BF16", 2),
    "i64": ("I64", 8),
    "i32": ("I32", 4),
    "bool": ("BOOL", 1),
}

# Size budget (docs/testing-strategy.md §3). A fixture is one case: its `.safetensors` and `.json`.
MAX_FIXTURE_BYTES = 1024 * 1024
MAX_SMALL_TOTAL_BYTES = 50 * 1024 * 1024

# Bound on a safetensors header we are willing to read. Fixture headers are a few hundred bytes.
MAX_HEADER_BYTES = 1024 * 1024

SIDECAR_KEYS = (
    "schema_version",
    "op",
    "case",
    "description",
    "attributes",
    "inputs",
    "outputs",
    "tolerance",
    "reference",
    "notes",
    "seed",
    "generator",
    "versions",
)

# The keys of a model case sidecar (docs/testing-strategy.md §3.5), in order.
MODEL_SIDECAR_KEYS = (
    "schema_version",
    "model",
    "case",
    "description",
    "compute_dtype",
    "inputs",
    "outputs",
    "tolerance",
    "reference",
    "notes",
    "seed",
    "generator",
    "versions",
)

# The files of a model directory besides its cases (docs/testing-strategy.md §3.1).
MODEL_GRAPH = "model.graph.json"
MODEL_WEIGHTS = "model.safetensors"
COMPUTE_DTYPES = ("f32", "f16", "bf16")

# The keys of a sidecar for an op with params (docs/testing-strategy.md §3.2): `params` right after
# `inputs`. Which ops have params is the op catalog's business (crates/polypous-ir/tests/catalog.rs
# checks it); here both forms are valid.
SIDECAR_KEYS_WITH_PARAMS = SIDECAR_KEYS[:6] + ("params",) + SIDECAR_KEYS[6:]

# Op sidecar schema version 3 (docs/testing-strategy.md §3.11): `output_tolerances` after `tolerance`.
SIDECAR3_KEYS = SIDECAR_KEYS[:8] + ("output_tolerances",) + SIDECAR_KEYS[8:]
SIDECAR3_KEYS_WITH_PARAMS = SIDECAR3_KEYS[:6] + ("params",) + SIDECAR3_KEYS[6:]


# Float formats by safetensors dtype: (struct code of the bit pattern, mantissa bits, exponent bits).
# Used to find subnormal values, which fixtures must not contain (docs/specs/graph-ir.md §3.1.8:
# devices may flush them to zero, so results involving them are backend-defined).
FLOAT_BITS: dict[str, tuple[str, int, int]] = {
    "F32": ("I", 23, 8),
    "F16": ("H", 10, 5),
    "BF16": ("H", 7, 8),
}


class FixtureError(Exception):
    """A fixture file is malformed or does not match its sidecar."""


def canonical_json(obj: Any) -> str:
    """The exact text written for a sidecar: 2-space indent, ASCII only, LF, trailing newline."""
    return json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def read_safetensors_header(path: str, extra_dtypes: dict[str, int] | None = None) -> dict[str, Any]:
    """Reads and bounds-checks the JSON header of a safetensors file.

    Returns the header without `__metadata__`. Raises FixtureError on any inconsistency: header
    length, dtype, shape, data offsets that overlap, leave gaps or don't match the file size.
    `extra_dtypes` (safetensors dtype -> element size) admits dtypes beyond `DTYPES`, such as `U8`
    for the block bytes of the quant fixtures (docs/testing-strategy.md §3.12).
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise FixtureError(f"{path}: shorter than the 8-byte header length")
        (n,) = struct.unpack("<Q", prefix)
        if n > MAX_HEADER_BYTES or n > size - 8:
            raise FixtureError(f"{path}: header length {n} is out of bounds")
        raw = f.read(n)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FixtureError(f"{path}: header is not valid JSON: {e}") from e
    if not isinstance(header, dict):
        raise FixtureError(f"{path}: header is not a JSON object")
    header.pop("__metadata__", None)
    by_name = {st: (name, width) for name, (st, width) in DTYPES.items()}
    by_name.update({st: (st.lower(), width) for st, width in (extra_dtypes or {}).items()})
    spans = []
    for name, info in header.items():
        if not isinstance(info, dict):
            raise FixtureError(f"{path}: tensor {name!r} entry is not an object")
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dtype not in by_name:
            raise FixtureError(f"{path}: tensor {name!r} has unsupported dtype {dtype!r}")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            raise FixtureError(f"{path}: tensor {name!r} has a bad shape {shape!r}")
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(isinstance(o, int) for o in offsets)
            and 0 <= offsets[0] <= offsets[1]
        ):
            raise FixtureError(f"{path}: tensor {name!r} has bad data offsets {offsets!r}")
        expected = math.prod(shape) * by_name[dtype][1]
        if offsets[1] - offsets[0] != expected:
            raise FixtureError(f"{path}: tensor {name!r} needs {expected} bytes, has {offsets[1] - offsets[0]}")
        spans.append((offsets[0], offsets[1]))
    position = 0
    for start, end in sorted(spans):
        if start != position:
            raise FixtureError(f"{path}: tensor data has a gap or overlap at byte {start}")
        position = end
    if position != size - 8 - n:
        raise FixtureError(f"{path}: tensor data covers {position} bytes, file has {size - 8 - n}")
    return header


def validate_case(json_path: str) -> list[str]:
    """Checks a sidecar against the schema and against its safetensors file. Returns problems."""
    problems: list[str] = []
    try:
        with open(json_path, encoding="utf-8") as f:
            text = f.read()
        sidecar = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return [f"{json_path}: cannot read sidecar: {e}"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    v3 = sidecar.get("schema_version") == OP_SCHEMA3_VERSION
    keys = SIDECAR3_KEYS if v3 else SIDECAR_KEYS
    if tuple(sidecar.keys()) not in ((SIDECAR3_KEYS, SIDECAR3_KEYS_WITH_PARAMS) if v3 else (SIDECAR_KEYS, SIDECAR_KEYS_WITH_PARAMS)):
        problems.append(
            f"{json_path}: keys {list(sidecar.keys())} differ from the schema {list(keys)} "
            "(with `params` after `inputs` for ops with params)"
        )
        return problems
    if sidecar["schema_version"] not in (SCHEMA_VERSION, OP_SCHEMA3_VERSION):
        problems.append(
            f"{json_path}: schema_version {sidecar['schema_version']!r} is not {SCHEMA_VERSION} or {OP_SCHEMA3_VERSION}"
        )
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if sidecar["op"] != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: op {sidecar['op']!r} does not match the directory name")
    problems += tolerance_problems(json_path, sidecar["tolerance"], allow_scale=v3)
    if v3:
        problems += output_tolerance_problems(json_path, sidecar)
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    scales = scale_problems(json_path, sidecar, header) if v3 and not problems else ([], [])
    problems += scales[0]
    problems += entry_problems(json_path, st_path, sidecar, header, ("inputs", "params", "outputs"), scales[1])
    return problems + subnormal_problems(st_path, header)


def tolerance_problems(json_path: str, tol: Any, allow_scale: bool = False) -> list[str]:
    """A sidecar tolerance must be `{"exact", "atol", "rtol"}`, non-negative, and exact only with zeros.
    Schema 3 (`allow_scale`) admits a fourth key, `scale`: a tensor name, only on inexact tolerances
    (docs/testing-strategy.md §3.11)."""
    keys = ["exact", "atol", "rtol"] + (["scale"] if allow_scale and isinstance(tol, dict) and "scale" in tol else [])
    if not (
        isinstance(tol, dict)
        and list(tol) == keys
        and isinstance(tol["exact"], bool)
        and all(isinstance(tol[k], (int, float)) and not isinstance(tol[k], bool) and tol[k] >= 0 for k in ("atol", "rtol"))
        and (not tol["exact"] or tol["atol"] == tol["rtol"] == 0)
        and ("scale" not in tol or (isinstance(tol["scale"], str) and not tol["exact"]))
    ):
        return [f"{json_path}: bad tolerance {tol!r}"]
    return []


def output_tolerance_problems(json_path: str, sidecar: dict[str, Any]) -> list[str]:
    """Schema 3's `output_tolerances`: an object whose keys name outputs and whose values are
    tolerances that differ from `tolerance` (docs/testing-strategy.md §3.11)."""
    tols = sidecar["output_tolerances"]
    if not isinstance(tols, dict):
        return [f"{json_path}: output_tolerances must be an object"]
    outputs = sidecar["outputs"]
    names = [o.get("name") for o in outputs if isinstance(o, dict)] if isinstance(outputs, list) else []
    problems = []
    for name, tol in tols.items():
        if name not in names:
            problems.append(f"{json_path}: output_tolerances names {name!r}, which is not an output")
        problems += tolerance_problems(json_path, tol, allow_scale=True)
        if tol == sidecar["tolerance"]:
            problems.append(f"{json_path}: output_tolerances[{name!r}] repeats `tolerance`")
    return problems


def scale_problems(json_path: str, sidecar: dict[str, Any], header: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Schema 3's `scale` tensors (docs/testing-strategy.md §3.11): each output whose tolerance has
    `scale` needs `scale_<output>`, an F32 tensor of the output's shape. Returns the problems and the
    scale names that are in the file (allowed besides the declared tensors)."""
    problems: list[str] = []
    found: list[str] = []
    outputs = sidecar["outputs"] if isinstance(sidecar["outputs"], list) else []
    declared = {e.get("name") for role in ("inputs", "params", "outputs") for e in sidecar.get(role, []) if isinstance(e, dict)}
    for out in outputs:
        if not isinstance(out, dict):
            continue
        name = out.get("name")
        tol = sidecar["output_tolerances"].get(name, sidecar["tolerance"])
        if "scale" not in tol:
            continue
        scale = tol["scale"]
        if scale != f"scale_{name}":
            problems.append(f"{json_path}: the scale of output {name!r} is {scale!r}, not 'scale_{name}'")
            continue
        if scale in declared:
            problems.append(f"{json_path}: scale tensor {scale!r} is also an input, param or output")
            continue
        info = header.get(scale)
        if info is None:
            problems.append(f"{json_path}: scale tensor {scale!r} is missing from the safetensors file")
            continue
        found.append(scale)
        if info["dtype"] != "F32" or info["shape"] != out.get("shape"):
            problems.append(
                f"{json_path}: scale tensor {scale!r} is {info['dtype']} {info['shape']}, "
                f"expected F32 {out.get('shape')} (the shape of {name!r})"
            )
    return problems, found


def entry_problems(
    json_path: str,
    st_path: str,
    sidecar: dict[str, Any],
    header: dict[str, Any],
    roles: tuple[str, ...],
    others: list[str] | None = None,
) -> list[str]:
    """The tensor lists of a sidecar (`roles` that are present) against the safetensors header: each
    entry `{"name", "dtype", "shape"}` is in the file with that dtype and shape, names are unique and
    the file has no other tensors than these and `others` (checked by the caller). `outputs` must
    not be empty."""
    problems: list[str] = []
    declared: list[str] = []
    for role in roles:
        if role not in sidecar:
            continue
        entries = sidecar[role]
        if not isinstance(entries, list) or (role == "outputs" and not entries):
            problems.append(f"{json_path}: {role} must be a list (outputs non-empty)")
            continue
        for entry in entries:
            if not (isinstance(entry, dict) and set(entry) == {"name", "dtype", "shape"}):
                problems.append(f"{json_path}: bad {role} entry {entry!r}")
                continue
            name, dtype, shape = entry["name"], entry["dtype"], entry["shape"]
            declared.append(name)
            info = header.get(name)
            if info is None:
                problems.append(f"{json_path}: {role} tensor {name!r} is missing from {st_path}")
            elif dtype not in DTYPES or DTYPES[dtype][0] != info["dtype"] or shape != info["shape"]:
                problems.append(
                    f"{json_path}: {role} tensor {name!r} is {dtype} {shape} in the sidecar, "
                    f"{info['dtype']} {info['shape']} in the file"
                )
    if len(set(declared)) != len(declared):
        problems.append(f"{json_path}: tensor names are not unique")
    extra = sorted(set(header) - set(declared) - set(others or ()))
    if extra:
        problems.append(f"{json_path}: {st_path} has undeclared tensors {extra}")
    return problems


def read_sidecar(json_path: str) -> tuple[Any, str | None]:
    """The parsed JSON of a sidecar and its text, or `(None, problem)`."""
    try:
        with open(json_path, encoding="utf-8") as f:
            text = f.read()
        return json.loads(text), text
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"{json_path}: cannot read: {e}"


def read_model_graph(model_dir: str) -> tuple[dict[str, Any] | None, list[str]]:
    """The graph document of a model directory, checked for what the case checks need: an object
    with `inputs`, `outputs` and `params` lists of named entries, params with literal shapes. Full
    validation is polypous-ir's (the Rust model tests load every graph)."""
    path = os.path.join(model_dir, MODEL_GRAPH)
    graph, text = read_sidecar(path)
    if graph is None:
        return None, [text or f"{path}: cannot read"]
    if not isinstance(graph, dict):
        return None, [f"{path}: not a JSON object"]
    for key in ("inputs", "outputs", "params"):
        entries = graph.get(key)
        if not (isinstance(entries, list) and all(isinstance(e, dict) and isinstance(e.get("name"), str) for e in entries)):
            return None, [f"{path}: {key} must be a list of objects with a name"]
    for p in graph["params"]:
        shape = p.get("shape")
        if not (isinstance(shape, list) and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)):
            return None, [f"{path}: param {p['name']!r} has no literal shape"]
    return graph, []


def validate_model_weights(model_dir: str, graph: dict[str, Any]) -> list[str]:
    """`model.safetensors` holds exactly the graph's params, as F32 with the declared shapes, and no
    subnormal values (runtime.md §2: strict name match)."""
    st_path = os.path.join(model_dir, MODEL_WEIGHTS)
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return [str(e)]
    problems = []
    declared = {p["name"]: p["shape"] for p in graph["params"]}
    if len(declared) != len(graph["params"]):
        problems.append(f"{st_path}: the graph declares a param twice")
    for name in sorted(set(declared) - set(header)):
        problems.append(f"{st_path}: param {name!r} is missing")
    for name in sorted(set(header) - set(declared)):
        problems.append(f"{st_path}: tensor {name!r} is not a param of the graph")
    for name in sorted(set(header) & set(declared)):
        info = header[name]
        if info["dtype"] != "F32" or info["shape"] != declared[name]:
            problems.append(
                f"{st_path}: param {name!r} is {info['dtype']} {info['shape']}, the graph declares F32 {declared[name]}"
            )
    return problems + subnormal_problems(st_path, header)


def validate_model_case(json_path: str, graph: dict[str, Any]) -> list[str]:
    """Checks a model case sidecar against the schema (docs/testing-strategy.md §3.5), the model's
    graph (input and output names in order; float inputs in the compute dtype) and its safetensors
    file. Returns problems."""
    sidecar, text = read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    if tuple(sidecar.keys()) != MODEL_SIDECAR_KEYS:
        return [f"{json_path}: keys {list(sidecar.keys())} differ from the schema {list(MODEL_SIDECAR_KEYS)}"]
    problems: list[str] = []
    if sidecar["schema_version"] != SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {SCHEMA_VERSION}")
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if sidecar["model"] != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: model {sidecar['model']!r} does not match the directory name")
    compute = sidecar["compute_dtype"]
    if compute not in COMPUTE_DTYPES:
        problems.append(f"{json_path}: compute_dtype {compute!r} is not one of {list(COMPUTE_DTYPES)}")
    problems += tolerance_problems(json_path, sidecar["tolerance"])
    for role, key in (("inputs", "inputs"), ("outputs", "outputs")):
        entries = sidecar[role]
        names = [e.get("name") for e in entries] if isinstance(entries, list) and all(isinstance(e, dict) for e in entries) else None
        want = [e["name"] for e in graph[key]]
        if names != want:
            problems.append(f"{json_path}: {role} {names} differ from the graph's {key} {want} (same names, same order)")
    for spec, entry in zip(graph["inputs"], sidecar["inputs"] if isinstance(sidecar["inputs"], list) else []):
        if spec.get("dtype") == "float" and isinstance(entry, dict) and entry.get("dtype") != compute:
            problems.append(f"{json_path}: input {spec['name']!r} is {entry.get('dtype')}, the compute dtype is {compute}")
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    problems += entry_problems(json_path, st_path, sidecar, header, ("inputs", "outputs"))
    return problems + subnormal_problems(st_path, header)


def validate_model_dir(model_dir: str) -> list[str]:
    """Checks one `models/<model>/` directory: its graph, its weights and every case (a `.json`
    other than the graph, with a `.safetensors` next to it). No other files are allowed."""
    if not os.path.isfile(os.path.join(model_dir, MODEL_GRAPH)):
        return [f"{model_dir}: no {MODEL_GRAPH}"]
    graph, problems = read_model_graph(model_dir)
    if graph is None:
        return problems
    problems += validate_model_weights(model_dir, graph)
    names = sorted(os.listdir(model_dir))
    cases = 0
    for name in names:
        path = os.path.join(model_dir, name)
        stem, ext = os.path.splitext(name)
        if name in (MODEL_GRAPH, MODEL_WEIGHTS):
            continue
        if os.path.isdir(path) or ext not in (".json", ".safetensors") or "." in stem:
            problems.append(f"{path}: unexpected file in a model directory")
        elif ext == ".json":
            cases += 1
            problems += validate_model_case(path, graph)
        elif stem + ".json" not in names:
            problems.append(f"{path}: no JSON sidecar")
    if cases == 0:
        problems.append(f"{model_dir}: no cases")
    return problems


def subnormal_problems(st_path: str, header: dict[str, Any]) -> list[str]:
    """Float tensors of a safetensors file that contain subnormal values (non-zero, exponent bits all
    zero). `header` comes from `read_safetensors_header`, which checked the offsets."""
    with open(st_path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(8 + n)
        data = f.read()
    problems = []
    for name, info in sorted(header.items()):
        if info["dtype"] not in FLOAT_BITS:
            continue
        code, mantissa, _ = FLOAT_BITS[info["dtype"]]
        start, end = info["data_offsets"]
        count = (end - start) // struct.calcsize(code)
        values = struct.unpack(f"<{count}{code}", data[start:end])
        exponent_mask = ((1 << (struct.calcsize(code) * 8 - 1)) - 1) & ~((1 << mantissa) - 1)
        bad = [i for i, v in enumerate(values) if v & exponent_mask == 0 and v & ((1 << mantissa) - 1)]
        if bad:
            problems.append(
                f"{st_path}: tensor {name!r} has subnormal values at flat indices {bad[:8]}; devices may "
                "flush them to zero (graph-ir.md §3.1.8), so fixtures use normal values"
            )
    return problems


def list_files(root: str) -> list[str]:
    """All files under `root`, as sorted '/'-separated relative paths. Empty if root is missing."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), root)
            found.append(rel.replace(os.sep, "/"))
    return sorted(found)


def compare_trees(committed: str, generated: str) -> list[str]:
    """Compares committed fixtures with freshly generated ones, byte for byte.

    Returns one line per problem: a fixture that differs, one the generator produces that is not
    committed (missing), and a committed file that no case produces (extra).
    """
    have, want = set(list_files(committed)), set(list_files(generated))
    problems = [f"missing: {p} (generated, not committed)" for p in sorted(want - have)]
    problems += [f"extra: {p} (committed, no case generates it)" for p in sorted(have - want)]
    for rel in sorted(have & want):
        with open(os.path.join(committed, rel), "rb") as a, open(os.path.join(generated, rel), "rb") as b:
            if a.read() != b.read():
                problems.append(f"changed: {rel} (differs from the generator's output)")
    return problems


def fixture_key(rel: str) -> str:
    """The fixture a file belongs to: its path up to the first `.` of the file name. A case's
    `.safetensors` and `.json` are one fixture, and so are a model's `model.graph.json` and
    `model.safetensors` (docs/testing-strategy.md §3.1)."""
    head, name = os.path.split(rel)
    return os.path.join(head, name.split(".", 1)[0]).replace(os.sep, "/")


def fixture_sizes(root: str) -> dict[str, int]:
    """Bytes per fixture under `root` (`fixture_key`)."""
    sizes: dict[str, int] = {}
    for rel in list_files(root):
        key = fixture_key(rel)
        sizes[key] = sizes.get(key, 0) + os.path.getsize(os.path.join(root, rel))
    return sizes


def check_sizes(
    root: str,
    max_fixture: int = MAX_FIXTURE_BYTES,
    max_total: int = MAX_SMALL_TOTAL_BYTES,
) -> list[str]:
    """Problems with the size budget of `fixtures/small/`: a fixture too large, or the total."""
    sizes = fixture_sizes(root)
    problems = [
        f"{key}: {size} bytes, budget is {max_fixture} per fixture"
        for key, size in sorted(sizes.items())
        if size >= max_fixture
    ]
    total = sum(sizes.values())
    if total >= max_total:
        problems.append(f"{root}: {total} bytes in total, budget is {max_total}")
    return problems


# ---------------------------------------------------------------------------------------------
# Gradient fixtures: op sidecar schema version 2 (docs/testing-strategy.md §3.6), in
# `fixtures/small/grads/<op>/<case>.{json,safetensors}`.

GRAD_SCHEMA_VERSION = 2
GRAD_MODES = ("inference", "training")
# The only ops with training-mode cases, and the key each of them adds in training mode.
GRAD_TRAINING_KEYS = {"nn.dropout": "mask", "nn.batch_norm": "running_stats"}
# batch_norm's running statistics: params that never get a gradient (graph-ir.md §3.1.11).
RUNNING_STATS = ("running_mean", "running_var")


def grad_sidecar_keys(op: Any, mode: Any, with_params: bool) -> tuple[str, ...]:
    """The keys of a schema-2 sidecar, in order: §3.2's keys plus `mode`, `mask` (dropout in training
    mode), `upstream`, `running_stats` (batch_norm in training mode), `gradients` and
    `gradient_tolerance`."""
    extra = GRAD_TRAINING_KEYS.get(op) if mode == "training" else None
    keys = ["schema_version", "op", "case", "description", "mode", "attributes", "inputs"]
    keys += ["params"] if with_params else []
    keys += ["mask"] if extra == "mask" else []
    keys += ["upstream", "outputs"]
    keys += ["running_stats"] if extra == "running_stats" else []
    keys += ["gradients", "tolerance", "gradient_tolerance", "reference", "notes", "seed", "generator", "versions"]
    return tuple(keys)


def _named_entries(entries: Any, extra: tuple[str, ...] = ()) -> list[dict[str, Any]] | None:
    """`entries` if it is a list of `{"name", *extra, "dtype", "shape"}` objects (keys in that order)
    with a string name, a known dtype and a shape of non-negative integers; otherwise None."""
    keys = ["name", *extra, "dtype", "shape"]
    if not isinstance(entries, list):
        return None
    for e in entries:
        if not (
            isinstance(e, dict)
            and list(e) == keys
            and all(isinstance(e[k], str) for k in ("name", *extra))
            and e["dtype"] in DTYPES
            and isinstance(e["shape"], list)
            and all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in e["shape"])
        ):
            return None
    return entries


def output_port_name(output: str) -> str:
    """The port of an output tensor (§3.2 names): `out` -> `out`, `out0` -> `0` (core.split), `values`."""
    return output[3:] if output.startswith("out") and output[3:].isdigit() else output


def validate_grad_case(json_path: str) -> list[str]:
    """Checks a gradient sidecar (schema version 2, docs/testing-strategy.md §3.6) against the schema
    and its safetensors file. Returns problems."""
    sidecar, text = read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    op, mode = sidecar.get("op"), sidecar.get("mode")
    want = grad_sidecar_keys(op, mode, "params" in sidecar)
    if tuple(sidecar.keys()) != want:
        return [f"{json_path}: keys {list(sidecar.keys())} differ from schema 2 for this op and mode {list(want)} "
                "(`mask` only for nn.dropout and `running_stats` only for nn.batch_norm, in training mode)"]
    problems: list[str] = []
    if sidecar["schema_version"] != GRAD_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {GRAD_SCHEMA_VERSION}")
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if not stem.endswith("_f32"):
        problems.append(f"{json_path}: gradient case names end in _f32 (gradients are f32 only in M2)")
    if op != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: op {op!r} does not match the directory name")
    if mode not in GRAD_MODES:
        problems.append(f"{json_path}: mode {mode!r} is not one of {list(GRAD_MODES)}")
    elif mode == "training" and op not in GRAD_TRAINING_KEYS:
        problems.append(f"{json_path}: only {sorted(GRAD_TRAINING_KEYS)} have training-mode cases")
    problems += tolerance_problems(json_path, sidecar["tolerance"])
    problems += tolerance_problems(json_path, sidecar["gradient_tolerance"])

    inputs = _named_entries(sidecar["inputs"])
    params = _named_entries(sidecar.get("params", []))
    outputs = _named_entries(sidecar["outputs"])
    upstream = _named_entries(sidecar["upstream"], ("port",))
    gradients = _named_entries(sidecar["gradients"], ("of",))
    running = _named_entries(sidecar.get("running_stats", []), ("param",))
    mask = _named_entries([sidecar["mask"]]) if "mask" in sidecar else []
    lists = {"inputs": inputs, "params": params, "outputs": outputs, "upstream": upstream, "gradients": gradients,
             "running_stats": running, "mask": mask}
    bad = [k for k, v in lists.items() if v is None]
    if bad:
        return problems + [f"{json_path}: malformed {', '.join(bad)} (entries are {{\"name\", …, \"dtype\", \"shape\"}})"]
    assert inputs is not None and params is not None and outputs is not None and upstream is not None
    assert gradients is not None and running is not None and mask is not None  # checked just above
    if not outputs:
        problems.append(f"{json_path}: outputs must not be empty")
    floats = ("f32",)
    for role, entries in (("inputs", inputs), ("params", params), ("outputs", outputs)):
        for e in entries:
            if e["dtype"] in ("f16", "bf16"):
                problems.append(f"{json_path}: {role} tensor {e['name']!r} is {e['dtype']}; gradient fixtures are f32")
    for role, entries in (("upstream", upstream), ("gradients", gradients), ("running_stats", running), ("mask", mask)):
        for e in entries:
            if e["dtype"] not in floats:
                problems.append(f"{json_path}: {role} tensor {e['name']!r} is {e['dtype']}, not f32")

    by_name = {e["name"]: e for e in inputs + params}
    x = by_name.get("x")
    if mask and (mask[0]["name"] != "mask" or x is None or mask[0]["shape"] != x["shape"]):
        problems.append(f"{json_path}: mask must be named mask and have x's shape")
    # Upstream: one per float output port, in port order, named grad_<port>, with the output's shape.
    float_outputs = [e for e in outputs if e["dtype"] in floats]
    ports = [output_port_name(e["name"]) for e in float_outputs]
    if [u["port"] for u in upstream] != ports:
        problems.append(f"{json_path}: upstream ports {[u['port'] for u in upstream]} differ from the float output "
                        f"ports {ports} (one per float output, in order)")
    for u, o in zip(upstream, float_outputs):
        if u["name"] != "grad_" + u["port"] or u["shape"] != o["shape"]:
            problems.append(f"{json_path}: upstream {u['name']!r} must be grad_{u['port']} with {o['name']}'s shape")
    # Running statistics: new values of running_mean, then running_var, with the params' shapes.
    if running:
        if [(r["name"], r["param"]) for r in running] != [("new_" + p, p) for p in RUNNING_STATS]:
            problems.append(f"{json_path}: running_stats must be new_running_mean, new_running_var of those params")
        for r in running:
            p = by_name.get(r["param"])
            if p is None or p not in params or r["shape"] != p["shape"]:
                problems.append(f"{json_path}: running statistic {r['name']!r} has no param {r['param']!r} of its shape")
    # Gradients: every float input in order, then every param but the running statistics.
    want_of = [e["name"] for e in inputs if e["dtype"] in floats]
    want_of += [e["name"] for e in params if e["name"] not in RUNNING_STATS]
    if [g["of"] for g in gradients] != want_of:
        problems.append(f"{json_path}: gradients are of {[g['of'] for g in gradients]}, expected {want_of} "
                        "(every float input in order, then every param but the running statistics)")
    for g in gradients:
        target = by_name.get(g["of"])
        if g["name"] != "grad_" + g["of"] or target is None or g["shape"] != target["shape"]:
            problems.append(f"{json_path}: gradient {g['name']!r} must be grad_{g['of']} with {g['of']}'s shape")

    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    plain = {role: [{"name": e["name"], "dtype": e["dtype"], "shape": e["shape"]} for e in entries]
             for role, entries in lists.items()}
    problems += entry_problems(json_path, st_path, plain, header,
                               ("inputs", "params", "mask", "upstream", "outputs", "running_stats", "gradients"))
    return problems + subnormal_problems(st_path, header)


# ---------------------------------------------------------------------------------------------
# Initial-value fixtures (docs/testing-strategy.md §3.9), in `fixtures/small/init/<kind>/<case>`.

INIT_SCHEMA_VERSION = 1
INIT_SIDECAR_KEYS = (
    "schema_version",
    "kind",
    "case",
    "description",
    "seed",
    "param",
    "outputs",
    "tolerance",
    "reference",
    "notes",
    "generator",
    "versions",
)
INIT_PARAM_KEYS = ("name", "shape", "init", "role", "fans")
INIT_KINDS = (
    "zeros", "ones", "constant", "uniform", "normal",
    "kaiming_uniform", "kaiming_normal", "xavier_uniform", "xavier_normal",
)
INIT_FAN_KINDS = ("kaiming_uniform", "kaiming_normal", "xavier_uniform", "xavier_normal")
INIT_NORMAL_KINDS = ("normal", "kaiming_normal", "xavier_normal")
# The roles with fans (graph-ir.md §2.4.1, "Fans").
FAN_ROLES = {("nn.linear", "weight"), ("nn.embedding", "weight"), ("nn.conv1d", "weight"), ("nn.conv2d", "weight")}


def _is_uint(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate_init_case(json_path: str) -> list[str]:
    """Checks an initial-value sidecar (docs/testing-strategy.md §3.9) against the schema and its
    safetensors file: one `values` tensor, F32, with the param's shape. Returns problems."""
    sidecar, text = read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    if tuple(sidecar.keys()) != INIT_SIDECAR_KEYS:
        return [f"{json_path}: keys {list(sidecar.keys())} differ from the schema {list(INIT_SIDECAR_KEYS)}"]
    problems: list[str] = []
    if sidecar["schema_version"] != INIT_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {INIT_SCHEMA_VERSION}")
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    kind = sidecar["kind"]
    if kind not in INIT_KINDS:
        problems.append(f"{json_path}: kind {kind!r} is not one of {list(INIT_KINDS)}")
    if kind != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: kind {kind!r} does not match the directory name")
    if not _is_uint(sidecar["seed"]) or sidecar["seed"] >= 1 << 64:
        problems.append(f"{json_path}: seed must be a u64")
    param = sidecar["param"]
    if not (isinstance(param, dict) and tuple(param) == INIT_PARAM_KEYS):
        return problems + [f"{json_path}: param must have exactly the keys {list(INIT_PARAM_KEYS)}"]
    shape = param["shape"]
    if not (isinstance(param["name"], str) and isinstance(shape, list) and shape and all(_is_uint(d) and d > 0 for d in shape)):
        problems.append(f"{json_path}: param needs a name and a literal shape")
        shape = None
    init = param["init"]
    if not (isinstance(init, dict) and init.get("kind") == kind):
        problems.append(f"{json_path}: param.init must be an init object of kind {kind!r}")
    role = param["role"]
    if role is not None and not (isinstance(role, dict) and list(role) == ["op", "param"]
                                 and all(isinstance(v, str) for v in role.values())):
        problems.append(f"{json_path}: param.role must be null or {{\"op\", \"param\"}}")
        role = None
    fans = param["fans"]
    has_fans = role is not None and (role["op"], role["param"]) in FAN_ROLES
    if kind in INIT_FAN_KINDS and not has_fans:
        problems.append(f"{json_path}: a fan-based kind needs a role with fans")
    if has_fans and shape is not None:
        rf = math.prod(shape[2:]) if len(shape) >= 2 else 0
        want = {"fan_in": shape[1] * rf, "fan_out": shape[0] * rf} if len(shape) >= 2 else None
        if fans != want:
            problems.append(f"{json_path}: param.fans {fans!r} differ from the fans of its shape {want!r}")
    elif fans is not None:
        problems.append(f"{json_path}: param.fans must be null for a role without fans")
    tol = sidecar["tolerance"]
    want_ulp = 1 if kind in INIT_NORMAL_KINDS else 0
    if not (isinstance(tol, dict) and list(tol) == ["ulp"] and tol["ulp"] in (0, want_ulp)):
        problems.append(f"{json_path}: tolerance must be {{\"ulp\": {want_ulp}}} for {kind} (or 0)")
    outputs = _named_entries(sidecar["outputs"])
    if outputs is None or [e["name"] for e in outputs] != ["values"] or outputs[0]["dtype"] != "f32" or (
        shape is not None and outputs[0]["shape"] != shape
    ):
        return problems + [f"{json_path}: outputs must be one f32 tensor `values` with the param's shape"]
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    problems += entry_problems(json_path, st_path, sidecar, header, ("outputs",))
    return problems + subnormal_problems(st_path, header)


# ---------------------------------------------------------------------------------------------
# Training-mode graph fixtures: model fixtures with case schema version 2 (docs/testing-strategy.md
# §3.10), in `fixtures/small/training/<model>/`.

TRAINING_SCHEMA_VERSION = 2


def training_sidecar_keys(mode: Any) -> tuple[str, ...]:
    """The keys of a schema-2 model case, in order (`training`, `running_stats` and `masks` only in
    training mode)."""
    keys = ["schema_version", "model", "case", "description", "compute_dtype", "mode"]
    keys += ["training"] if mode == "training" else []
    keys += ["inputs", "outputs"]
    keys += ["running_stats", "masks"] if mode == "training" else []
    keys += ["upstream", "gradients", "tolerance", "gradient_tolerance", "reference", "notes", "seed",
             "generator", "versions"]
    return tuple(keys)


def graph_param_uses(graph: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """Every (node path, op, op param, graph param) of a graph after expanding repeats, in document
    order, iterations in order."""
    out: list[tuple[str, str, str, str]] = []

    def walk(nodes: Any, path: str, prefix: str) -> None:
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict):
                continue
            if node.get("op") == "repeat":
                body = node.get("body") or {}
                count = node.get("count")
                for i in range(count if _is_uint(count) and count <= 65536 else 0):
                    inner = prefix + str(body.get("params_prefix", "")).replace("{i}", str(i))
                    walk(body.get("nodes"), f"{path}{node.get('id')}[{i}]/", inner)
            else:
                for role, name in (node.get("params") or {}).items():
                    out.append((f"{path}{node.get('id')}", str(node.get("op")), role, prefix + str(name)))

    walk(graph.get("nodes"), "", "")
    return out


def graph_dropouts(graph: dict[str, Any]) -> list[str]:
    """The node paths of every `nn.dropout` with `p > 0`, iterations in order (document order)."""
    out: list[str] = []

    def walk(nodes: Any, path: str) -> None:
        for node in nodes if isinstance(nodes, list) else []:
            if not isinstance(node, dict):
                continue
            if node.get("op") == "repeat":
                count = node.get("count")
                for i in range(count if _is_uint(count) and count <= 65536 else 0):
                    walk((node.get("body") or {}).get("nodes"), f"{path}{node.get('id')}[{i}]/")
            elif node.get("op") == "nn.dropout" and (node.get("attrs") or {}).get("p", 0.5) > 0:
                out.append(f"{path}{node.get('id')}")

    walk(graph.get("nodes"), "")
    return out


def trainable_params(graph: dict[str, Any]) -> list[str]:
    """Trainable params in declaration order (training.md §1.1): `trainable` true (the default) and
    not used as a batch_norm running statistic."""
    stats = {name for _, op, role, name in graph_param_uses(graph) if op == "nn.batch_norm" and role in RUNNING_STATS}
    return [p["name"] for p in graph["params"] if p.get("trainable", True) and p["name"] not in stats]


def validate_training_case(json_path: str, graph: dict[str, Any]) -> list[str]:
    """Checks a training-mode model case (schema version 2, docs/testing-strategy.md §3.10) against
    the schema, the model's graph and its safetensors file. Returns problems."""
    sidecar, text = read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    mode = sidecar.get("mode")
    want = training_sidecar_keys(mode)
    if tuple(sidecar.keys()) != want:
        return [f"{json_path}: keys {list(sidecar.keys())} differ from schema 2 for mode {mode!r} {list(want)}"]
    problems: list[str] = []
    if sidecar["schema_version"] != TRAINING_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {TRAINING_SCHEMA_VERSION}")
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if sidecar["model"] != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: model {sidecar['model']!r} does not match the directory name")
    if mode not in GRAD_MODES:
        problems.append(f"{json_path}: mode {mode!r} is not one of {list(GRAD_MODES)}")
    if sidecar["compute_dtype"] != "f32":
        problems.append(f"{json_path}: compute_dtype must be f32 (gradients and training mode are f32 only in M2)")
    if mode == "training":
        t = sidecar["training"]
        if not (isinstance(t, dict) and list(t) == ["seed", "step"] and all(_is_uint(v) and v < 1 << 64 for v in t.values())):
            problems.append(f"{json_path}: training must be {{\"seed\", \"step\"}}, both u64")
    problems += tolerance_problems(json_path, sidecar["tolerance"])
    problems += tolerance_problems(json_path, sidecar["gradient_tolerance"])
    lists = {
        "inputs": _named_entries(sidecar["inputs"]),
        "outputs": _named_entries(sidecar["outputs"]),
        "running_stats": _named_entries(sidecar.get("running_stats", []), ("param",)),
        "masks": _named_entries(sidecar.get("masks", []), ("node",)),
        "upstream": _named_entries(sidecar["upstream"], ("output",)),
        "gradients": _named_entries(sidecar["gradients"], ("param",)),
    }
    bad = [k for k, v in lists.items() if v is None]
    if bad:
        return problems + [f"{json_path}: malformed {', '.join(bad)} (entries are {{\"name\", …, \"dtype\", \"shape\"}})"]
    ins, outs = lists["inputs"], lists["outputs"]
    assert all(v is not None for v in lists.values())  # checked just above
    for role, key in (("inputs", "inputs"), ("outputs", "outputs")):
        names, want_names = [e["name"] for e in lists[role]], [e["name"] for e in graph[key]]
        if names != want_names:
            problems.append(f"{json_path}: {role} {names} differ from the graph's {key} {want_names}")
    for e in ins + outs:
        if e["dtype"] in ("f16", "bf16"):
            problems.append(f"{json_path}: tensor {e['name']!r} is {e['dtype']}; training fixtures are f32")
    declared = {p["name"]: p["shape"] for p in graph["params"]}
    # Running statistics: those of every batch_norm node in document order, mean before var.
    uses = graph_param_uses(graph)
    # The order is the order the nodes run in (runtime.md §3.3), which the runtime test checks.
    want_stats = [name for _, op, role, name in uses if op == "nn.batch_norm" and role in RUNNING_STATS] if mode == "training" else []
    if sorted((r["name"], r["param"]) for r in lists["running_stats"]) != sorted(("new/" + p, p) for p in want_stats):
        problems.append(f"{json_path}: running_stats must be new/<param> of every running statistic {want_stats}")
    for r in lists["running_stats"]:
        if r["dtype"] != "f32" or r["shape"] != declared.get(r["param"]):
            problems.append(f"{json_path}: running statistic {r['name']!r} must be f32 with its param's shape")
    # Masks: one bool mask per dropout node path with p > 0.
    want_masks = graph_dropouts(graph) if mode == "training" else []
    if [(m["name"], m["node"]) for m in lists["masks"]] != [("mask/" + p, p) for p in want_masks]:
        problems.append(f"{json_path}: masks must be mask/<node path> of {want_masks}, in order")
    for m in lists["masks"]:
        if m["dtype"] != "bool":
            problems.append(f"{json_path}: mask {m['name']!r} must be bool")
    # Upstream: one per float graph output, named grad/<output>, with its shape.
    floats = [o for o in outs if o["dtype"] == "f32"]
    if [(u["name"], u["output"], u["shape"]) for u in lists["upstream"]] != [("grad/" + o["name"], o["name"], o["shape"]) for o in floats]:
        problems.append(f"{json_path}: upstream must be grad/<output> for every float output, with its shape")
    # Gradients: trainable params only, in declaration order, with their shapes.
    trainable = trainable_params(graph)
    grads = [(g["param"], g["name"]) for g in lists["gradients"]]
    if any(p not in trainable or n != "grad/" + p for p, n in grads) or [p for p, _ in grads] != [p for p in trainable if p in dict(grads)]:
        problems.append(f"{json_path}: gradients must be grad/<param> of trainable params {trainable}, in declaration order")
    for g in lists["gradients"]:
        if g["dtype"] != "f32" or g["shape"] != declared.get(g["param"]):
            problems.append(f"{json_path}: gradient {g['name']!r} must be f32 with its param's shape")
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    plain = {role: [{"name": e["name"], "dtype": e["dtype"], "shape": e["shape"]} for e in entries]
             for role, entries in lists.items()}
    problems += entry_problems(json_path, st_path, plain, header,
                               ("inputs", "outputs", "running_stats", "masks", "upstream", "gradients"))
    return problems + subnormal_problems(st_path, header)


def validate_training_dir(model_dir: str) -> list[str]:
    """Checks one `training/<model>/` directory: graph, weights (as in §3.5) and every case."""
    if not os.path.isfile(os.path.join(model_dir, MODEL_GRAPH)):
        return [f"{model_dir}: no {MODEL_GRAPH}"]
    graph, problems = read_model_graph(model_dir)
    if graph is None:
        return problems
    problems += validate_model_weights(model_dir, graph)
    names = sorted(os.listdir(model_dir))
    cases = 0
    for name in names:
        path = os.path.join(model_dir, name)
        stem, ext = os.path.splitext(name)
        if name in (MODEL_GRAPH, MODEL_WEIGHTS):
            continue
        if os.path.isdir(path) or ext not in (".json", ".safetensors") or "." in stem:
            problems.append(f"{path}: unexpected file in a training model directory")
        elif ext == ".json":
            cases += 1
            problems += validate_training_case(path, graph)
        elif stem + ".json" not in names:
            problems.append(f"{path}: no JSON sidecar")
    if cases == 0:
        problems.append(f"{model_dir}: no cases")
    return problems


# ---------------------------------------------------------------------------------------------
# Training component fixtures (docs/testing-strategy.md §3.7), in
# `fixtures/small/train/<component>/<case>.{json,safetensors}`: the optimizers, gradient clipping
# and the schedules (#79), and the losses (#80).

TRAIN_SCHEMA_VERSION = 1
TRAIN_SIDECAR_KEYS = (
    "schema_version",
    "component",
    "case",
    "description",
    "config",
    "inputs",
    "outputs",
    "tolerance",
    "reference",
    "notes",
    "seed",
    "generator",
    "versions",
)
# Schedule sidecars add `values` after `outputs`.
TRAIN_SCHEDULE_KEYS = TRAIN_SIDECAR_KEYS[:7] + ("values",) + TRAIN_SIDECAR_KEYS[7:]
# The fields of each optimizer kind (training.md §2.8) and its state names (§5.2).
TRAIN_OPTIMIZER_FIELDS = {
    "sgd": ("lr", "momentum", "dampening", "nesterov", "weight_decay"),
    "adam": ("lr", "betas", "eps", "weight_decay"),
    "adamw": ("lr", "betas", "eps", "weight_decay"),
}
TRAIN_SCHEDULE_FIELDS = {
    "constant": (),
    "step": ("every", "gamma"),
    "cosine": ("warmup_steps", "min_lr"),
    "linear_warmup": ("warmup_steps",),
}
# The fields of each loss kind besides `kind` (training.md §2.6; `prediction` and `target` are
# left out of a fixture's config, §3.7), with their JSON type check.
TRAIN_LOSS_FIELDS = {
    "mse": {},
    "cross_entropy": {"label_smoothing": lambda v: _is_number(v) and 0 <= v <= 1},
    "binary_cross_entropy": {"with_logits": lambda v: isinstance(v, bool)},
}
TRAIN_OPTIMIZER_STEPS = 3
# testing-strategy.md §2.
TRAIN_OPTIMIZER_TOLERANCE = {"exact": False, "atol": 1e-6, "rtol": 1e-6}
TRAIN_CLIP_TOLERANCE = {"exact": False, "atol": 1e-5, "rtol": 1e-3}
TRAIN_LOSS_TOLERANCE = {"exact": False, "atol": 1e-5, "rtol": 1e-3}
TRAIN_COSINE_ATOL_PER_LR = 1e-14


def train_components() -> tuple[str, ...]:
    return (
        tuple(f"optimizer.{k}" for k in TRAIN_OPTIMIZER_FIELDS)
        + ("gradient_clip",)
        + tuple(f"schedule.{k}" for k in TRAIN_SCHEDULE_FIELDS)
        + tuple(f"loss.{k}" for k in TRAIN_LOSS_FIELDS)
    )


def optimizer_state_names(kind: str, config: dict[str, Any]) -> tuple[str, ...]:
    if kind == "sgd":
        return ("momentum_buffer",) if config.get("momentum", 0) != 0 else ()
    return ("exp_avg", "exp_avg_sq")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _train_config_problems(json_path: str, component: str, config: Any) -> list[str]:
    """The `config` object of a training component sidecar: the kind and the field names of
    training.md §2.8 (the ranges are the Rust config types' business; their tests check them)."""
    bad = f"{json_path}: bad config {config!r}"
    if not isinstance(config, dict):
        return [bad]
    if component.startswith("optimizer."):
        kind = component.split(".", 1)[1]
        fields = set(config) - {"kind"}
        if config.get("kind") != kind or not fields <= set(TRAIN_OPTIMIZER_FIELDS[kind]):
            return [f"{bad}: needs kind {kind!r} and only the fields {list(TRAIN_OPTIMIZER_FIELDS[kind])}"]
        lr = config.get("lr", 1e-3)
        if not (_is_number(lr) and lr >= 0):
            return [f"{bad}: lr must be a number >= 0"]
        return []
    if component.startswith("loss."):
        kind = component.split(".", 1)[1]
        fields = TRAIN_LOSS_FIELDS[kind]
        if config.get("kind") != kind or not set(config) - {"kind"} <= set(fields):
            return [f"{bad}: needs kind {kind!r} and only the fields {list(fields)} (no prediction or target)"]
        if not all(fields[k](v) for k, v in config.items() if k != "kind"):
            return [f"{bad}: label_smoothing must be a number in [0, 1] and with_logits a bool"]
        return []
    if component == "gradient_clip":
        if list(config) != ["max_norm"] or not (_is_number(config["max_norm"]) and config["max_norm"] > 0):
            return [f"{bad}: must be {{\"max_norm\": number > 0}}"]
        return []
    kind = component.split(".", 1)[1]
    if list(config) != ["lr", "total_steps", "schedule"]:
        return [f"{bad}: must have exactly the keys lr, total_steps, schedule"]
    lr, total, schedule = config["lr"], config["total_steps"], config["schedule"]
    if not (_is_number(lr) and lr >= 0) or not (_is_uint(total) and total >= 1):
        return [f"{bad}: lr must be a number >= 0 and total_steps an integer >= 1"]
    if not (isinstance(schedule, dict) and schedule.get("kind") == kind
            and set(schedule) - {"kind"} <= set(TRAIN_SCHEDULE_FIELDS[kind])):
        return [f"{bad}: schedule needs kind {kind!r} and only the fields {list(TRAIN_SCHEDULE_FIELDS[kind])}"]
    return []


def validate_train_case(json_path: str) -> list[str]:
    """Checks a training component sidecar (docs/testing-strategy.md §3.7) against the schema and,
    except for schedules, its safetensors file: keys and their order, the component, the config's
    kind, the tensor names of the component, the tolerance of testing-strategy.md §2 and, for
    schedules, one value per step and no tensors. Returns problems."""
    sidecar, text = read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict):
        return [f"{json_path}: sidecar is not a JSON object"]
    component = sidecar.get("component")
    if component not in train_components():
        return [f"{json_path}: component {component!r} is not one of {list(train_components())}"]
    schedule = component.startswith("schedule.")
    want_keys = TRAIN_SCHEDULE_KEYS if schedule else TRAIN_SIDECAR_KEYS
    if tuple(sidecar.keys()) != want_keys:
        return [f"{json_path}: keys {list(sidecar.keys())} differ from the schema {list(want_keys)}"]
    problems: list[str] = []
    if sidecar["schema_version"] != TRAIN_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {TRAIN_SCHEMA_VERSION}")
    if text != canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if component != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: component {component!r} does not match the directory name")
    if not _is_uint(sidecar["seed"]) or sidecar["seed"] >= 1 << 64:
        problems.append(f"{json_path}: seed must be a u64")
    config = sidecar["config"]
    config_problems = _train_config_problems(json_path, component, config)
    problems += config_problems
    problems += tolerance_problems(json_path, sidecar["tolerance"])
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    if schedule:
        if sidecar["inputs"] != [] or sidecar["outputs"] != []:
            problems.append(f"{json_path}: a schedule case has no inputs and no outputs")
        if os.path.exists(st_path):
            problems.append(f"{st_path}: a schedule case has no safetensors file")
        if not config_problems:
            values = sidecar["values"]
            if not (isinstance(values, list) and len(values) == config["total_steps"]
                    and all(_is_number(v) for v in values)):
                problems.append(f"{json_path}: values must be total_steps ({config['total_steps']}) finite numbers")
            want_tol = (
                {"exact": False, "atol": TRAIN_COSINE_ATOL_PER_LR * config["lr"], "rtol": 0}
                if component == "schedule.cosine" else {"exact": True, "atol": 0, "rtol": 0}
            )
            if sidecar["tolerance"] != want_tol:
                problems.append(f"{json_path}: tolerance must be {want_tol} (testing-strategy.md §2)")
        return problems
    inputs, outputs = _named_entries(sidecar["inputs"]), _named_entries(sidecar["outputs"])
    if inputs is None or outputs is None:
        return problems + [f"{json_path}: inputs and outputs must be lists of {{\"name\", \"dtype\", \"shape\"}}"]
    in_names = [e["name"] for e in inputs]
    out_names = [e["name"] for e in outputs]
    shapes = {e["name"]: e["shape"] for e in inputs + outputs}
    dtypes = {e["name"]: e["dtype"] for e in inputs + outputs}
    class_indices = component == "loss.cross_entropy"
    if any(dt != "f32" for name, dt in dtypes.items() if not (class_indices and name == "target")):
        problems.append(f"{json_path}: training component tensors are f32 (class indices i64)")
    if component.startswith("loss."):
        want_tol = TRAIN_LOSS_TOLERANCE
        if in_names != ["prediction", "target"] or out_names != ["loss", "grad_prediction"]:
            problems.append(f"{json_path}: inputs must be ['prediction', 'target'] and outputs ['loss', 'grad_prediction']")
        else:
            p, t = shapes["prediction"], shapes["target"]
            if shapes["loss"] != [1] or shapes["grad_prediction"] != p:
                problems.append(f"{json_path}: loss has shape [1] and grad_prediction the prediction's shape")
            if not p or 0 in p:
                problems.append(f"{json_path}: the prediction must be [B, ...] with every dim at least 1")
            elif class_indices:
                if dtypes["target"] != "i64" or len(p) != 2 or t != p[:1]:
                    problems.append(f"{json_path}: cross_entropy needs a prediction [B, C] and i64 class indices [B]")
            elif t != p:
                problems.append(f"{json_path}: the target has the prediction's shape (no broadcasting)")
    elif component == "gradient_clip":
        want_tol = TRAIN_CLIP_TOLERANCE
        n = len(inputs)
        want_in = [f"grad_{i}" for i in range(n)]
        want_out = ["total_norm"] + [f"clipped_{i}" for i in range(n)]
        if n == 0 or in_names != want_in or out_names != want_out:
            problems.append(f"{json_path}: inputs must be {want_in or ['grad_0', '...']} and outputs {want_out}")
        elif shapes["total_norm"] != [1] or any(shapes[f"clipped_{i}"] != shapes[f"grad_{i}"] for i in range(n)):
            problems.append(f"{json_path}: total_norm has shape [1] and clipped_i the shape of grad_i")
    else:
        want_tol = TRAIN_OPTIMIZER_TOLERANCE
        states = optimizer_state_names(component.split(".", 1)[1], config if isinstance(config, dict) else {})
        want_in = ["param"] + [f"grad_{s}" for s in range(1, TRAIN_OPTIMIZER_STEPS + 1)]
        want_out = [f"{name}_{s}" for s in range(1, TRAIN_OPTIMIZER_STEPS + 1) for name in ("param",) + states]
        if in_names != want_in or out_names != want_out:
            problems.append(f"{json_path}: inputs must be {want_in} and outputs {want_out} (training.md §5.2's state names)")
        elif any(shape != shapes["param"] for shape in shapes.values()):
            problems.append(f"{json_path}: every tensor has the param's shape")
    if sidecar["tolerance"] != want_tol:
        problems.append(f"{json_path}: tolerance must be {want_tol} (testing-strategy.md §2)")
    try:
        header = read_safetensors_header(st_path)
    except (OSError, FixtureError) as e:
        return problems + [str(e)]
    problems += entry_problems(json_path, st_path, sidecar, header, ("inputs", "outputs"))
    return problems + subnormal_problems(st_path, header)


# ---------------------------------------------------------------------------------------------
# Tiny LLM fixtures (docs/testing-strategy.md §3.13), in `fixtures/small/llm/`: the suite sidecar
# `tiny.json`, and per model `model.json` and the reference cases `torch_<format>_kv<cache>` and
# `llamacpp_<format>` (each a `.json` with its `.safetensors`). Written by gen_llm_tiny.py.

LLM_SCHEMA_VERSION = 1
LLM_SUITE = "tiny.json"
LLM_MODEL = "model.json"
LLM_SUITE_KEYS = (
    "schema_version", "description", "models", "formats", "tokenizer", "prompts", "n_predict",
    "torch_tolerances", "llamacpp_rules", "llama_cpp", "torch_config", "generator", "versions", "tokenizers",
    "llamacpp_libm",
)
# A tokenizer of `tokenizers` (the models of fixtures-llm-tiny-v2 that don't use the suite's).
LLM_TOKENIZER_KEYS = (
    "models", "files", "vocab_size", "bos", "eos", "add_bos", "special_tokens", "gguf_model", "gguf_pre", "training",
    "prompt_ids",
)
# An HF config.json variant of a model (`config_<variant>.json`, e.g. Phi-3's long-context RoPE).
LLM_CONFIG_VARIANT_RE = re.compile(r"^config_[a-z0-9_]+\.json$")
LLM_MODEL_KEYS = (
    "schema_version", "model", "description", "architecture", "config", "init", "files", "gguf", "release",
    "generator", "versions",
)
LLM_TORCH_KEYS = (
    "schema_version", "model", "case", "description", "format", "file", "file_sha256", "kv_cache", "compute_dtype",
    "sliding_window", "prompts", "tensors", "tolerance", "reference", "notes", "generator", "versions",
)
LLM_LLAMACPP_KEYS = (
    "schema_version", "model", "case", "description", "format", "file", "file_sha256", "kv_cache", "compute_dtype",
    "prompts", "tensors", "rule", "reference", "notes", "generator", "versions",
)
LLM_TORCH_PROMPT_KEYS = ("name", "n_prompt", "logits", "tokens", "min_gap", "distinct_tokens")
LLM_LLAMACPP_PROMPT_KEYS = ("name", "n_prompt", "logits", "tokens", "gaps", "robust_tokens", "top_k_margin", "compare_top_k")
LLM_KV_CACHES = ("f32", "f16")
LLM_NAME_RE = re.compile(r"^[a-z0-9_]+$")


def _llm_json(path: str, keys: tuple[str, ...]) -> tuple[dict[str, Any] | None, list[str]]:
    """A sidecar with exactly `keys` in order, schema version 1, written in canonical form."""
    doc, text = read_sidecar(path)
    if doc is None:
        return None, [text or f"{path}: cannot read"]
    if not isinstance(doc, dict) or tuple(doc) != keys:
        return None, [f"{path}: keys must be exactly {list(keys)} in this order"]
    problems = []
    if doc["schema_version"] != LLM_SCHEMA_VERSION:
        problems.append(f"{path}: schema_version must be {LLM_SCHEMA_VERSION}")
    if text != canonical_json(doc):
        problems.append(f"{path}: not in the generator's canonical form (2-space indent, ASCII, LF)")
    return doc, problems


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _llm_suite(path: str) -> tuple[dict[str, Any] | None, list[str]]:
    suite, problems = _llm_json(path, LLM_SUITE_KEYS)
    if suite is None:
        return None, problems
    models, formats, prompts = suite["models"], suite["formats"], suite["prompts"]
    vocab = suite["tokenizer"].get("vocab_size") if isinstance(suite["tokenizer"], dict) else None
    if not (isinstance(models, list) and models and all(isinstance(m, str) and LLM_NAME_RE.match(m) for m in models)):
        problems.append(f"{path}: models must be a non-empty list of [a-z0-9_] names")
    if not (isinstance(formats, list) and formats and all(isinstance(f, str) and LLM_NAME_RE.match(f) for f in formats)):
        problems.append(f"{path}: formats must be a non-empty list of [a-z0-9_] names")
    if not (_is_int(suite["n_predict"]) and suite["n_predict"] > 0):
        problems.append(f"{path}: n_predict must be a positive integer")
    if not (_is_int(vocab) and vocab > 0):
        problems.append(f"{path}: tokenizer.vocab_size must be a positive integer")
    ok = isinstance(prompts, list) and prompts
    for p in prompts if ok else []:
        if not (isinstance(p, dict) and list(p) == ["name", "text", "ids"] and isinstance(p["name"], str)
                and LLM_NAME_RE.match(p["name"]) and isinstance(p["text"], str) and isinstance(p["ids"], list)
                and p["ids"] and all(_is_int(i) and 0 <= i < (vocab or 0) for i in p["ids"])):
            ok = False
    if not ok:
        problems.append(f"{path}: prompts must be a non-empty list of {{name, text, ids}} with ids in the vocabulary")
    problems += _llm_tokenizers(path, suite)
    libm = suite["llamacpp_libm"]
    if not (isinstance(libm, dict) and list(libm) == ["reference_libc", "models", "rule"]
            and isinstance(libm["reference_libc"], str) and libm["reference_libc"] and isinstance(libm["rule"], str)
            and isinstance(libm["models"], list) and all(m in (models or []) for m in libm["models"])):
        problems.append(f"{path}: llamacpp_libm must be {{reference_libc, models (of the suite), rule}}")
    tols = suite["torch_tolerances"]
    if not (isinstance(tols, dict) and list(tols) == list(LLM_KV_CACHES)):
        problems.append(f"{path}: torch_tolerances must have the keys {list(LLM_KV_CACHES)}")
    else:
        for tol in tols.values():
            problems += tolerance_problems(path, tol)
    return (suite if not problems else None), problems


def _llm_tokenizers(path: str, suite: dict[str, Any]) -> list[str]:
    """`tokenizers`: each entry's keys, models of the suite (each in at most one entry), the
    prompts' ids in the entry's vocabulary and in tiny.json's prompt order."""
    toks = suite["tokenizers"]
    if not isinstance(toks, dict):
        return [f"{path}: tokenizers must be an object"]
    problems, seen = [], set()
    names = [p.get("name") for p in suite["prompts"] if isinstance(p, dict)] if isinstance(suite["prompts"], list) else []
    for name, t in toks.items():
        where = f"{path}: tokenizers[{name!r}]"
        if not (LLM_NAME_RE.match(name) and isinstance(t, dict) and tuple(t) == LLM_TOKENIZER_KEYS):
            problems.append(f"{where}: must be named [a-z0-9_] with exactly the keys {list(LLM_TOKENIZER_KEYS)}")
            continue
        models = t["models"]
        if not (isinstance(models, list) and models and all(m in suite["models"] and m not in seen for m in models)):
            problems.append(f"{where}: models must be models of the suite, each in one tokenizer only")
        else:
            seen.update(models)
        vocab = t["vocab_size"]
        if not (_is_int(vocab) and vocab > 0 and isinstance(t["add_bos"], bool) and isinstance(t["special_tokens"], dict)
                and all(_is_int(i) and 0 <= i < vocab for i in t["special_tokens"].values())):
            problems.append(f"{where}: vocab_size, add_bos and special_tokens (ids in the vocabulary) are malformed")
            continue
        ids = t["prompt_ids"]
        if not (isinstance(ids, dict) and list(ids) == names
                and all(isinstance(v, list) and v and all(_is_int(i) and 0 <= i < vocab for i in v) for v in ids.values())):
            problems.append(f"{where}: prompt_ids must give every prompt of tiny.json, in order, ids in the vocabulary")
    return problems


def llm_prompt_ids(suite: dict[str, Any], model: str) -> dict[str, list[int]]:
    """The prompts' ids for `model`: its tokenizer's in `tokenizers`, else the suite tokenizer's."""
    for t in suite["tokenizers"].values():
        if model in t["models"]:
            return dict(t["prompt_ids"])
    return {p["name"]: p["ids"] for p in suite["prompts"]}


def _llm_tensors(path: str, st_path: str, doc: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """The `tensors` list against the safetensors header, in order, with no `__metadata__`."""
    try:
        header = read_safetensors_header(st_path)
    except FixtureError as e:
        return None, [str(e)]
    entries = doc["tensors"]
    expected = {}
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and list(e) == ["name", "dtype", "shape"] and e["dtype"] in DTYPES:
            expected[e["name"]] = (DTYPES[e["dtype"]][0], e["shape"])
    if not isinstance(entries, list) or len(expected) != len(entries):
        return None, [f"{path}: tensors must be a list of {{name, dtype, shape}} with unique names and known dtypes"]
    got = {name: (info["dtype"], info["shape"]) for name, info in header.items()}
    if got != expected:
        return None, [f"{path}: tensors do not match the header of {os.path.basename(st_path)}"]
    return header, subnormal_problems(st_path, header)


def _llm_case(path: str, model: str, suite: dict[str, Any], vocab: int | None = None) -> list[str]:
    """One case pair; `vocab`: the model's logits width (its model.json), else the suite tokenizer's."""
    case = os.path.splitext(os.path.basename(path))[0]
    torch_case = case.startswith("torch_")
    doc, problems = _llm_json(path, LLM_TORCH_KEYS if torch_case else LLM_LLAMACPP_KEYS)
    if doc is None:
        return problems
    st_path = os.path.splitext(path)[0] + ".safetensors"
    if doc["model"] != model or doc["case"] != case:
        problems.append(f"{path}: model and case must be {model!r} and {case!r}")
    fmt, cache = doc["format"], doc["kv_cache"]
    want = f"torch_{fmt}_kv{cache}" if torch_case else f"llamacpp_{fmt}"
    if fmt not in suite["formats"] or cache not in LLM_KV_CACHES or case != want:
        problems.append(f"{path}: format {fmt!r} and kv_cache {cache!r} must be known and match the case name")
    if doc["compute_dtype"] != "f32":
        problems.append(f"{path}: compute_dtype must be 'f32'")
    if not (isinstance(doc["file"], str) and doc["file"].startswith(f"llm-tiny/{model}/") and isinstance(doc["file_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", doc["file_sha256"])):
        problems.append(f"{path}: file must be a fixtures/cache path under llm-tiny/{model}/ with its SHA-256")
    if torch_case:
        problems += tolerance_problems(path, doc["tolerance"])
        if doc["tolerance"] != suite["torch_tolerances"].get(cache):
            problems.append(f"{path}: tolerance differs from tiny.json's torch_tolerances[{cache!r}]")
    elif not isinstance(doc["rule"], dict) or doc["rule"] not in suite["llamacpp_rules"].values():
        problems.append(f"{path}: rule must be one of tiny.json's llamacpp_rules")
    header, more = _llm_tensors(path, st_path, doc)
    problems += more
    if header is None:
        return problems
    n_predict = suite["n_predict"]
    vocab = vocab if vocab is not None else suite["tokenizer"]["vocab_size"]
    names = [p["name"] for p in suite["prompts"]]
    prompt_ids = llm_prompt_ids(suite, model)
    prompts = doc["prompts"]
    keys = LLM_TORCH_PROMPT_KEYS if torch_case else LLM_LLAMACPP_PROMPT_KEYS
    if not (isinstance(prompts, list) and [p.get("name") if isinstance(p, dict) else None for p in prompts] == names
            and all(list(p) == list(keys) for p in prompts)):
        return problems + [f"{path}: prompts must list tiny.json's prompts in order, each with the keys {list(keys)}"]
    used = set()
    for p, sp in zip(prompts, suite["prompts"]):
        n = len(prompt_ids[sp["name"]])
        shapes = {"logits": [n + n_predict - 1, vocab] if torch_case else [vocab], "tokens": [n_predict]}
        dtypes = {"logits": "F32", "tokens": "I64"}
        if not torch_case:
            shapes["gaps"], dtypes["gaps"] = [n_predict], "F32"
            if not (_is_int(p["robust_tokens"]) and 0 <= p["robust_tokens"] <= n_predict and isinstance(p["compare_top_k"], bool)):
                problems.append(f"{path}: prompt {p['name']!r}: robust_tokens must be 0..n_predict, compare_top_k a bool")
        if p["n_prompt"] != n:
            problems.append(f"{path}: prompt {p['name']!r}: n_prompt {p['n_prompt']} but tiny.json has {n} ids for {model}")
        for role, shape in shapes.items():
            name = p[role]
            used.add(name)
            if name not in header or header[name]["dtype"] != dtypes[role] or header[name]["shape"] != shape:
                problems.append(f"{path}: prompt {p['name']!r}: {role} must be {dtypes[role]} {shape}")
    if used != set(header):
        problems.append(f"{path}: tensors not named by any prompt: {sorted(set(header) - used)}")
    return problems


def validate_llm_dir(llm_dir: str) -> list[str]:
    """Everything under fixtures/small/llm/: the suite sidecar, each model's `model.json`, and
    every case pair; no other files."""
    files = list_files(llm_dir)
    suite_path = os.path.join(llm_dir, LLM_SUITE)
    if LLM_SUITE not in files:
        return [f"{suite_path}: missing (the suite sidecar, docs/testing-strategy.md §3.13)"]
    suite, problems = _llm_suite(suite_path)
    if suite is None:
        return problems
    present = set(files)
    vocabs: dict[str, int] = {}
    for model in suite["models"]:
        if f"{model}/{LLM_MODEL}" in present:
            doc, more = _llm_json(os.path.join(llm_dir, model, LLM_MODEL), LLM_MODEL_KEYS)
            problems += more
            if doc is not None and doc["model"] != model:
                problems.append(f"{os.path.join(llm_dir, model, LLM_MODEL)}: model must be {model!r}")
            vocab = doc["config"].get("vocab_size") if doc is not None and isinstance(doc["config"], dict) else None
            if _is_int(vocab) and vocab > 0:
                vocabs[model] = vocab
            elif doc is not None:
                problems.append(f"{os.path.join(llm_dir, model, LLM_MODEL)}: config.vocab_size must be a positive integer")
    for rel in files:
        parts = rel.split("/")
        stem, ext = os.path.splitext(parts[-1])
        if rel == LLM_SUITE:
            continue
        if len(parts) != 2 or parts[0] not in suite["models"]:
            problems.append(f"{os.path.join(llm_dir, rel)}: not a file of a model listed in {LLM_SUITE}")
            continue
        path = os.path.join(llm_dir, rel)
        if parts[1] == LLM_MODEL:
            continue
        if LLM_CONFIG_VARIANT_RE.match(parts[1]):
            doc, text = read_sidecar(path)
            if not (isinstance(doc, dict) and isinstance(doc.get("architectures"), list) and isinstance(doc.get("model_type"), str)):
                problems.append(f"{path}: an HF config variant must be a JSON object with architectures and model_type")
            elif text != canonical_json(doc):
                problems.append(f"{path}: not in the generator's canonical form (2-space indent, ASCII, LF)")
        elif ext == ".json" and (stem.startswith("torch_") or stem.startswith("llamacpp_")):
            if f"{parts[0]}/{stem}.safetensors" not in present:
                problems.append(f"{path}: no {stem}.safetensors next to it")
            else:
                problems += _llm_case(path, parts[0], suite, vocabs.get(parts[0]))
        elif ext == ".safetensors" and f"{parts[0]}/{stem}.json" in present:
            continue
        else:
            problems.append(f"{path}: only model.json, config_<variant>.json and torch_*/llamacpp_* case pairs belong in llm/<model>/")
    for model in suite["models"]:
        if f"{model}/{LLM_MODEL}" not in present:
            problems.append(f"{os.path.join(llm_dir, model, LLM_MODEL)}: missing")
    return problems


# The Llama-3.2-1B reference (owner decision D2, docs/testing-strategy.md §3.13), in
# `fixtures/small/llama32_1b/`: one case pair per run of gen_llama32_ref.py.
LLAMA32_RUNS = ("f64_kvf32", "f64_kvf16", "f32_kvf32")
LLAMA32_KEYS = (
    "schema_version", "model", "case", "description", "source", "dtype", "kv_cache", "n_predict", "prompts",
    "tensors", "reference", "notes", "generator", "versions",
)
LLAMA32_PROMPT_KEYS = ("name", "text", "ids", "token_ids", "logits", "lse", "tokens")


def validate_llama32_dir(path: str) -> list[str]:
    """Every file under fixtures/small/llama32_1b/: case pairs of the runs, nothing else."""
    files = list_files(path)
    problems = []
    for rel in files:
        stem, ext = os.path.splitext(rel)
        full = os.path.join(path, rel)
        if "/" in rel or stem not in LLAMA32_RUNS or ext not in (".json", ".safetensors"):
            problems.append(f"{full}: only <run>.json and <run>.safetensors of the runs {list(LLAMA32_RUNS)} belong here")
        elif ext == ".safetensors" and stem + ".json" not in files:
            problems.append(f"{full}: no JSON sidecar")
        elif ext == ".json":
            if stem + ".safetensors" not in files:
                problems.append(f"{full}: no {stem}.safetensors next to it")
            else:
                problems += _llama32_case(full, stem)
    return problems


def _llama32_case(path: str, run: str) -> list[str]:
    doc, problems = _llm_json(path, LLAMA32_KEYS)
    if doc is None:
        return problems
    if doc["model"] != "llama32_1b" or doc["case"] != run or f"{doc['dtype']}_kv{doc['kv_cache']}" != run:
        problems.append(f"{path}: model, case, dtype and kv_cache must agree with the run {run!r}")
    n_predict = doc["n_predict"]
    if not (_is_int(n_predict) and n_predict > 0):
        return problems + [f"{path}: n_predict must be a positive integer"]
    header, more = _llm_tensors(path, os.path.splitext(path)[0] + ".safetensors", doc)
    problems += more
    if header is None:
        return problems
    used = set()
    prompts = doc["prompts"]
    if not (isinstance(prompts, list) and prompts and all(isinstance(p, dict) and tuple(p) == LLAMA32_PROMPT_KEYS for p in prompts)):
        return problems + [f"{path}: prompts must be a non-empty list with the keys {list(LLAMA32_PROMPT_KEYS)}"]
    for p in prompts:
        names = [p[k] for k in ("token_ids", "logits", "lse", "tokens")]
        if not all(isinstance(n, str) and n in header for n in names) or not (isinstance(p["ids"], list) and p["ids"]):
            problems.append(f"{path}: prompt {p['name']!r} names tensors that are not in the file")
            continue
        used.update(names)
        rows = len(p["ids"]) + n_predict - 1
        k = header[p["token_ids"]]["shape"][0] if len(header[p["token_ids"]]["shape"]) == 1 else -1
        want = {p["token_ids"]: ("I64", [k]), p["logits"]: ("F32", [rows, k]), p["lse"]: ("F32", [rows]),
                p["tokens"]: ("I64", [n_predict])}
        for name, (dtype, shape) in want.items():
            if header[name]["dtype"] != dtype or header[name]["shape"] != shape:
                problems.append(f"{path}: prompt {p['name']!r}: {name} must be {dtype} {shape}")
    if used != set(header):
        problems.append(f"{path}: tensors not named by any prompt: {sorted(set(header) - used)}")
    return problems



# The Llama-3-8B exit reference (#151 D1-D3, docs/testing-strategy.md §3.16), in
# `fixtures/small/llama3_8b/`: `suite.json` and one case pair per selected prompt of gen_llama3_8b_ref.py.
LLAMA3_8B_SUITE = "suite.json"
LLAMA3_8B_SELECT = 3
LLAMA3_8B_TOP_K = 5
LLAMA3_8B_SUITE_KEYS = (
    "schema_version", "description", "model", "tokenizer", "n_predict", "n_ctx", "kv_cache", "threads", "threshold",
    "selection", "candidates", "selected", "rule", "f64_reference", "llama_cpp", "torch_config", "generator", "versions",
)
LLAMA3_8B_CANDIDATE_KEYS = (
    "name", "text", "ids", "tokens", "min_gap", "min_gap_step", "top_k_margins", "eog_steps", "max_error", "f64_cosine",
    "selected", "reason",
)
LLAMA3_8B_F64_SUFFIX = "_f64"
LLAMA3_8B_F64_KEYS = (
    "schema_version", "model", "case", "prompt", "description", "tensors", "logits", "cosine_min", "reference", "notes",
    "generator", "versions",
)
LLAMA3_8B_CASE_KEYS = (
    "schema_version", "model", "case", "description", "text", "ids", "n_prompt", "tensors", "logits", "tokens", "gaps",
    "min_gap", "top_k_margins", "clear_ranks", "f64_reference", "notes", "generator", "versions",
)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int_list(v: Any, below: int | None = None) -> bool:
    return isinstance(v, list) and all(_is_int(i) and i >= 0 and (below is None or i < below) for i in v)


def validate_llama3_8b_dir(path: str) -> list[str]:
    """Every file under fixtures/small/llama3_8b/: the suite, the selected prompts' llama.cpp and f64 case
    pairs, nothing else."""
    files = list_files(path)
    suite_path = os.path.join(path, LLAMA3_8B_SUITE)
    if LLAMA3_8B_SUITE not in files:
        return [f"{suite_path}: missing"]
    suite, problems = _llm_json(suite_path, LLAMA3_8B_SUITE_KEYS)
    if suite is None:
        return problems
    more, selected = _llama3_8b_suite(suite_path, suite)
    problems += more
    if selected is None:
        return problems
    stems = [s for n in selected for s in (n, n + LLAMA3_8B_F64_SUFFIX)]
    wanted = {LLAMA3_8B_SUITE} | {f"{s}{e}" for s in stems for e in (".json", ".safetensors")}
    for rel in files:
        if rel not in wanted:
            problems.append(f"{os.path.join(path, rel)}: only {LLAMA3_8B_SUITE} and the selected prompts' "
                            "<name> and <name>_f64 case pairs (.json, .safetensors) belong here")
    by_name = {c["name"]: c for c in suite["candidates"]}
    for name in selected:
        for stem in (name, name + LLAMA3_8B_F64_SUFFIX):
            if f"{stem}.json" not in files or f"{stem}.safetensors" not in files:
                problems.append(f"{os.path.join(path, stem)}: the selected prompt needs {stem}.json and {stem}.safetensors")
            elif stem == name:
                problems += _llama3_8b_case(os.path.join(path, f"{stem}.json"), by_name[name], suite)
            else:
                problems += _llama3_8b_f64_case(os.path.join(path, f"{stem}.json"), name, suite)
    return problems


def _llama3_8b_f64_case(path: str, name: str, suite: dict[str, Any]) -> list[str]:
    doc, problems = _llm_json(path, LLAMA3_8B_F64_KEYS)
    if doc is None:
        return problems
    if doc["model"] != "llama3_8b" or doc["case"] != name + LLAMA3_8B_F64_SUFFIX or doc["prompt"] != name:
        problems.append(f"{path}: model, case and prompt must be 'llama3_8b', {name + LLAMA3_8B_F64_SUFFIX!r} and {name!r}")
    if doc["cosine_min"] != suite["rule"].get("cosine_min_f64"):
        problems.append(f"{path}: cosine_min must be the suite's rule.cosine_min_f64")
    header, more = _llm_tensors(path, os.path.splitext(path)[0] + ".safetensors", doc)
    problems += more
    if header is None:
        return problems
    vocab = suite["model"]["vocab_size"]
    if set(header) != {doc["logits"]} or header[doc["logits"]]["dtype"] != "F32" or header[doc["logits"]]["shape"] != [vocab]:
        problems.append(f"{path}: logits must name the file's only tensor, F32 [{vocab}]")
    return problems


def _llama3_8b_suite(path: str, suite: dict[str, Any]) -> tuple[list[str], list[str] | None]:
    """The suite's own consistency: the threshold rule's rounding, and the selection rule of #151 D2
    applied to the recorded candidates."""
    problems = []
    model, tok, thr = suite["model"], suite["tokenizer"], suite["threshold"]
    vocab = model.get("vocab_size") if isinstance(model, dict) else None
    n_predict = suite["n_predict"]
    if not (_is_int(vocab) and vocab > 0 and _is_int(n_predict) and n_predict > 0):
        return [f"{path}: model.vocab_size and n_predict must be positive integers"], None
    if not (isinstance(tok, dict) and _int_list(tok.get("eog"), vocab) and _is_int(tok.get("bos"))):
        return [f"{path}: tokenizer.bos and tokenizer.eog must be ids of the vocabulary"], None
    if not (_is_int(suite["n_ctx"]) and suite["n_ctx"] > 0 and suite["kv_cache"] in LLM_KV_CACHES):
        problems.append(f"{path}: n_ctx must be a positive integer and kv_cache a cache dtype")
    worst = thr.get("max_error") if isinstance(thr, dict) else None
    if not (isinstance(worst, dict) and _is_num(worst.get("error")) and _is_num(thr.get("value"))):
        return problems + [f"{path}: threshold must have a value and max_error.error"], None
    value = thr["value"]
    want = max(0.5, math.ceil(round(2 * worst["error"] / 0.1, 9)) * 0.1)
    if abs(value - want) > 1e-9:
        problems.append(f"{path}: threshold.value {value} is not 2 x {worst['error']} rounded up to 0.1, at least 0.5")
    cands = suite["candidates"]
    if not (isinstance(cands, list) and cands and all(isinstance(c, dict) and tuple(c) == LLAMA3_8B_CANDIDATE_KEYS for c in cands)):
        return problems + [f"{path}: candidates must be a non-empty list with the keys {list(LLAMA3_8B_CANDIDATE_KEYS)}"], None
    names = [c["name"] for c in cands]
    if len(set(names)) != len(names) or not all(isinstance(n, str) and LLM_NAME_RE.match(n) and n != "suite"
                                                 and not n.endswith(LLAMA3_8B_F64_SUFFIX) for n in names):
        return problems + [f"{path}: candidate names must be unique [a-z0-9_] names other than 'suite', not ending in "
                           f"{LLAMA3_8B_F64_SUFFIX!r}"], None
    if worst.get("candidate") not in names:
        problems.append(f"{path}: threshold.max_error.candidate must name a candidate")
    passing = []
    for c in cands:
        where = f"{path}: candidate {c['name']!r}"
        if not (_int_list(c["ids"], vocab) and c["ids"] and c["ids"][0] == tok["bos"] and _int_list(c["tokens"], vocab)
                and len(c["tokens"]) == n_predict and isinstance(c["text"], str)):
            problems.append(f"{where}: ids must start with BOS, and tokens must be {n_predict} ids of the vocabulary")
            continue
        if not (_is_num(c["min_gap"]) and _is_num(c["max_error"]) and _is_num(c["f64_cosine"]) and isinstance(c["top_k_margins"], list)
                and len(c["top_k_margins"]) == LLAMA3_8B_TOP_K and all(_is_num(m) for m in c["top_k_margins"])
                and _int_list(c["eog_steps"], n_predict) and isinstance(c["selected"], bool) and isinstance(c["reason"], str)):
            problems.append(f"{where}: min_gap, max_error, top_k_margins ({LLAMA3_8B_TOP_K}), eog_steps, selected and reason are malformed")
            continue
        if c["eog_steps"] != [k for k, t in enumerate(c["tokens"]) if t in tok["eog"]]:
            problems.append(f"{where}: eog_steps do not match its tokens and tokenizer.eog")
        if c["max_error"] > worst["error"]:
            problems.append(f"{where}: max_error is larger than threshold.max_error.error")
        if c["min_gap"] >= value and not c["eog_steps"]:
            passing.append(c["name"])
    selected = passing[:LLAMA3_8B_SELECT]
    if len(selected) != LLAMA3_8B_SELECT:
        return problems + [f"{path}: {len(selected)} candidates pass the selection rule, {LLAMA3_8B_SELECT} are needed"], None
    if suite["selected"] != selected or [c["name"] for c in cands if c["selected"]] != selected:
        problems.append(f"{path}: selected must be the first {LLAMA3_8B_SELECT} passing candidates {selected}")
    rule = suite["rule"]
    if not (isinstance(rule, dict) and rule.get("tokens") == n_predict and rule.get("top_k") == LLAMA3_8B_TOP_K
            and rule.get("clear_ranks_margin") == value and _is_num(rule.get("cosine_min_llamacpp"))
            and _is_num(rule.get("cosine_min_f64"))
            and rule.get("n_ctx") == suite["n_ctx"] and rule.get("kv_cache") == suite["kv_cache"]):
        problems.append(f"{path}: rule must give tokens, cosine_min_llamacpp, cosine_min_f64, top_k {LLAMA3_8B_TOP_K}, the threshold as "
                        "clear_ranks_margin, n_ctx and kv_cache")
    return problems, selected


def _llama3_8b_case(path: str, cand: dict[str, Any], suite: dict[str, Any]) -> list[str]:
    doc, problems = _llm_json(path, LLAMA3_8B_CASE_KEYS)
    if doc is None:
        return problems
    name = cand["name"]
    vocab, n_predict, value = suite["model"]["vocab_size"], suite["n_predict"], suite["threshold"]["value"]
    if doc["model"] != "llama3_8b" or doc["case"] != name:
        problems.append(f"{path}: model and case must be 'llama3_8b' and {name!r}")
    if doc["text"] != cand["text"] or doc["ids"] != cand["ids"] or doc["n_prompt"] != len(cand["ids"]):
        problems.append(f"{path}: text, ids and n_prompt must be the suite's candidate {name!r}")
    if doc["min_gap"] != cand["min_gap"] or doc["top_k_margins"] != cand["top_k_margins"]:
        problems.append(f"{path}: min_gap and top_k_margins must be the suite's")
    if doc["clear_ranks"] != [k for k, m in enumerate(cand["top_k_margins"], 1) if m >= value]:
        problems.append(f"{path}: clear_ranks must be the k whose top_k_margins[k - 1] is at least the threshold {value}")
    st_path = os.path.splitext(path)[0] + ".safetensors"
    header, more = _llm_tensors(path, st_path, doc)
    problems += more
    if header is None:
        return problems
    want = {doc["logits"]: ("F32", [vocab]), doc["tokens"]: ("I64", [n_predict]), doc["gaps"]: ("F32", [n_predict])}
    if len(want) != 3 or set(want) != set(header):
        return problems + [f"{path}: logits, tokens and gaps must name the file's three tensors"]
    for t, (dtype, shape) in want.items():
        if header[t]["dtype"] != dtype or header[t]["shape"] != shape:
            problems.append(f"{path}: {t} must be {dtype} {shape}")
    if problems:
        return problems
    with open(st_path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(8 + n)
        data = f.read()

    def values(t: str, code: str) -> tuple:
        start, end = header[t]["data_offsets"]
        return struct.unpack(f"<{(end - start) // struct.calcsize(code)}{code}", data[start:end])

    if list(values(doc["tokens"], "q")) != cand["tokens"]:
        problems.append(f"{path}: tokens must be the suite's candidate tokens")
    gaps = values(doc["gaps"], "f")
    if min(gaps) < value or abs(min(gaps) - cand["min_gap"]) > 1e-6:
        problems.append(f"{path}: every gap must be at least the threshold {value}, the smallest equal to min_gap")
    if not all(math.isfinite(v) for v in values(doc["logits"], "f")):
        problems.append(f"{path}: logits must be finite")
    return problems

# CPU-independent PyTorch numerics for generators whose f64 results feed intermediate roundings
# (docs/testing-strategy.md §3.3, §3.13): ATen's generic kernels on every CPU, MKL's conditional
# numerical reproducibility path, and fixed thread counts. Set by the program before torch is
# imported, never by a module import (other generators' fixtures were made without it).
TORCH_THREADS = 4
TORCH_CPU_ENV = {
    "ATEN_CPU_CAPABILITY": "default",
    "MKL_CBWR": "COMPATIBLE",
    "OMP_NUM_THREADS": str(TORCH_THREADS),
    "MKL_NUM_THREADS": str(TORCH_THREADS),
}


def pin_torch_cpu_environment() -> list[str]:
    """Sets TORCH_CPU_ENV in os.environ where unset; returns the variables set to other values
    (the caller refuses to run). Call before torch is imported."""
    conflicts = [f"{k}={os.environ[k]!r} is set, the references need {k}={v!r}"
                 for k, v in TORCH_CPU_ENV.items() if k in os.environ and os.environ[k] != v]
    for k, v in TORCH_CPU_ENV.items():
        os.environ.setdefault(k, v)
    return conflicts


# ---------------------------------------------------------------------------------------------
# Tokenizer and chat-template fixtures (docs/testing-strategy.md §3.14), in `fixtures/small/tokenizer/`:
# corpus.json, fallbacks.json, and <family>/{hf,gguf,chat_hf,chat_gguf}.json.

TOKENIZER_SCHEMA_VERSION = 1
TOKENIZER_SOURCES = ("hf", "gguf")
TOKENIZER_CORPUS_KEYS = ("schema_version", "description", "notes", "cases", "long_cases", "generator", "versions")
TOKENIZER_CORPUS_CASE_KEYS = ("name", "purpose", "text")
TOKENIZER_LONG_CASE_KEYS = ("name", "purpose", "construction")
LONG_CONSTRUCTION_KEYS = ("repeat", "count", "suffix")
LONG_MAX_CHARS = 4 * 1024 * 1024  # an expanded long case is at most 4 Mi characters
TOKENIZER_HEAD_KEYS = ("schema_version", "kind", "family", "source", "description", "vocabulary", "reference",
                       "n_vocab", "bos", "eos", "add_bos", "add_eos")
TOKENIZER_TAIL_KEYS = ("notes", "cases", "long_cases", "generator", "versions")
CHAT_HEAD_KEYS = ("schema_version", "kind", "family", "source", "template", "bos_token", "eos_token", "prompt_rule",
                  "reference", "notes")
CHAT_TAIL_KEYS = ("cases", "generator", "versions")
FALLBACKS_KEYS = ("schema_version", "kind", "description", "templates", "cases", "generator", "versions")
# The definitions whose fallback template (pipelines.md §2.4) is tested, and the model template each
# one stands in for: (definition, family, source). The fallback texts come from pipelines.md §2.4.
FALLBACK_TEMPLATES = (("llama.polyp", "llama3", "hf"), ("qwen2.polyp", "qwen25", "hf"),
                      ("mistral.polyp", "mistral_v03", "gguf"), ("gemma2.polyp", "gemma2", "hf"),
                      ("phi3.polyp", "phi3", "gguf"))
TOKENIZER_VERSION_KEYS = ("python", "transformers", "tokenizers", "jinja2")


def long_case_text(construction: Any) -> str:
    """The text of a long corpus case (§3.14): `repeat` `count` times, then `suffix`. Raises
    ValueError for a construction that isn't one."""
    if not isinstance(construction, dict) or tuple(construction) != LONG_CONSTRUCTION_KEYS:
        raise ValueError(f"a construction is {{{', '.join(LONG_CONSTRUCTION_KEYS)}}}")
    rep, count, suffix = construction["repeat"], construction["count"], construction["suffix"]
    if not isinstance(rep, str) or not rep or not isinstance(suffix, str) or not _is_int(count) or count < 1:
        raise ValueError("repeat: a non-empty string, count: a positive integer, suffix: a string")
    if len(rep) * count + len(suffix) > LONG_MAX_CHARS:
        raise ValueError(f"the text is longer than {LONG_MAX_CHARS} characters")
    return rep * count + suffix


def run_lengths(ids: list[int]) -> list[list[int]]:
    """[id, ...] -> [[id, count], ...], each run maximal (§3.14's encoding of a long case's ids)."""
    out: list[list[int]] = []
    for i in ids:
        if out and out[-1][0] == i:
            out[-1][1] += 1
        else:
            out.append([i, 1])
    return out


def expand_run_lengths(runs: list[list[int]]) -> list[int]:
    return [i for i, n in runs for _ in range(n)]


def decoded_summary(text: str) -> dict[str, Any]:
    """A long case's decoded text (§3.14): its length in Unicode scalar values and its last 16."""
    return {"length": len(text), "end": text[-16:]}


_FALLBACK_BLOCK = re.compile(r"^([^\n`|]+):\n\n```jinja\n(.*?)\n```$", re.M | re.S)
_FALLBACK_ROW = re.compile(r"^\| `([a-z0-9_]+\.polyp)` \| ([^|]+?) \| [^|]+\|$", re.M)


def spec_fallback_templates(spec_text: str) -> dict[str, str]:
    """The fallback templates of pipelines.md §2.4 (the given text of the whole spec): definition file
    name -> the Jinja text of its fallback, exactly as the spec's code block holds it. Raises
    ValueError if the section, its table or a block is missing or ambiguous."""
    start = spec_text.find("\n### 2.4 Chat template\n")
    end = spec_text.find("\n### 2.5 ", start)
    if start < 0 or end < 0:
        raise ValueError("pipelines.md has no section 2.4 followed by 2.5")
    section = spec_text[start:end]
    blocks: dict[str, str] = {}
    for m in _FALLBACK_BLOCK.finditer(section):
        if m.group(1) in blocks:
            raise ValueError(f"two fallback blocks named {m.group(1)!r}")
        blocks[m.group(1)] = m.group(2)
    rows = {m.group(1): m.group(2).strip() for m in _FALLBACK_ROW.finditer(section)}
    out: dict[str, str] = {}
    for definition, _, _ in FALLBACK_TEMPLATES:
        name = rows.get(definition)
        if name is None:
            raise ValueError(f"section 2.4's table has no row for {definition}")
        if name not in blocks:
            raise ValueError(f"section 2.4 has no Jinja block {name!r} (the fallback of {definition})")
        if "\n" in blocks[name]:
            raise ValueError(f"the fallback block {name!r} is not one line")
        out[definition] = blocks[name]
    return out


def chat_fallbacks_problems(spec_text: str, data: Any, where: str = "chat_fallbacks.json") -> list[str]:
    """The test-data copy crates/polypous-pipelines/tests/data/chat_fallbacks.json (§3.14) against
    pipelines.md §2.4: {"_comment"?, "definitions": {file name: {"kind": "from_model", "fallback":
    {"template": text}}}} with exactly the spec's definitions and texts."""
    try:
        spec = spec_fallback_templates(spec_text)
    except ValueError as e:
        return [f"pipelines.md: {e}"]
    if not isinstance(data, dict) or tuple(k for k in data if k != "_comment") != ("definitions",) \
            or not isinstance(data["definitions"], dict):
        return [f"{where}: must be {{\"_comment\"?, \"definitions\": {{...}}}}"]
    defs = data["definitions"]
    problems = []
    if sorted(defs) != sorted(spec):
        problems.append(f"{where}: definitions {sorted(defs)}, pipelines.md 2.4 has {sorted(spec)}")
    for d, text in spec.items():
        want = {"kind": "from_model", "fallback": {"template": text}}
        if d in defs and defs[d] != want:
            problems.append(f"{where}: {d} differs from pipelines.md 2.4 (want {want!r})")
    return problems


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenizer_fixture_text(doc: dict[str, Any]) -> str:
    """The exact text of a tokenizer fixture file (§3.14): one top-level key per line, a list of
    objects (the cases) with one object per line, compact JSON otherwise, ASCII only, LF, a final newline."""
    def compact(v: Any) -> str:
        return json.dumps(v, ensure_ascii=True, allow_nan=False, separators=(",", ":"))

    lines = ["{"]
    items = list(doc.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            lines.append(f"  {compact(k)}: [")
            lines += [f"    {compact(x)}{',' if j < len(v) - 1 else ''}" for j, x in enumerate(v)]
            lines.append(f"  ]{comma}")
        else:
            lines.append(f"  {compact(k)}: {compact(v)}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _tok_json(path: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        doc = json.loads(text)
    except (OSError, ValueError) as e:
        return None, [f"{path}: unreadable: {e}"]
    if not isinstance(doc, dict):
        return None, [f"{path}: not a JSON object"]
    if text != tokenizer_fixture_text(doc):
        return doc, [f"{path}: not in the fixture layout of testing-strategy.md §3.14 (rerun the generator)"]
    problems = []
    if doc.get("schema_version") != TOKENIZER_SCHEMA_VERSION:
        problems.append(f"{path}: schema_version must be {TOKENIZER_SCHEMA_VERSION}")
    if not isinstance(doc.get("versions"), dict) or tuple(doc["versions"]) != TOKENIZER_VERSION_KEYS:
        problems.append(f"{path}: versions must have the keys {list(TOKENIZER_VERSION_KEYS)}")
    return doc, problems


def _ids_problems(where: str, ids: Any, n_vocab: int | None) -> list[str]:
    if not isinstance(ids, list) or not all(_is_int(i) and i >= 0 for i in ids):
        return [f"{where}: ids must be a list of non-negative integers"]
    if n_vocab is not None and any(i >= n_vocab for i in ids):
        return [f"{where}: an id is not below n_vocab {n_vocab}"]
    return []


def _keys_problems(where: str, obj: Any, head: tuple[str, ...], optional: tuple[str, ...] = (), tail: tuple[str, ...] = ()) -> list[str]:
    if not isinstance(obj, dict):
        return [f"{where}: not an object"]
    keys = tuple(obj)
    allowed = head + tuple(k for k in optional if k in obj) + tail
    if keys != allowed:
        return [f"{where}: keys {list(keys)}, expected {list(allowed)}"]
    return []


def _runs_problems(where: str, runs: Any, n_vocab: int | None) -> list[str]:
    if not isinstance(runs, list) or not runs or not all(
            isinstance(r, list) and len(r) == 2 and _is_int(r[0]) and r[0] >= 0 and _is_int(r[1]) and r[1] >= 1 for r in runs):
        return [f"{where}: must be a non-empty list of [id, count] (id >= 0, count >= 1)"]
    if any(a[0] == b[0] for a, b in zip(runs, runs[1:])):
        return [f"{where}: two runs of the same id in a row (each run must be maximal)"]
    if n_vocab is not None and any(r[0] >= n_vocab for r in runs):
        return [f"{where}: an id is not below n_vocab {n_vocab}"]
    return []


def _long_cases_problems(path: str, doc: dict[str, Any], long_corpus: dict[str, str], n_vocab: int | None,
                         decoded: bool) -> list[str]:
    cases = doc["long_cases"]
    names = [c.get("case") if isinstance(c, dict) else None for c in cases] if isinstance(cases, list) else None
    if names != list(long_corpus):
        return [f"{path}: long_cases must be the corpus's long cases, in corpus order"]
    problems = []
    for c in cases:
        where = f"{path}: long case {c['case']}"
        head = ("case", "ids", "ids_add_special") + (("decoded",) if decoded else ())
        more = _keys_problems(where, c, head)
        problems += more
        if more:
            continue
        for k in ("ids", "ids_add_special"):
            problems += _runs_problems(f"{where}: {k}", c[k], n_vocab)
        if decoded:
            d = c["decoded"]
            text = long_corpus[c["case"]]
            if not isinstance(d, dict) or tuple(d) != ("length", "end") or not _is_int(d["length"]) or d["length"] < 0 \
                    or not isinstance(d["end"], str) or len(d["end"]) != min(16, d["length"]):
                problems.append(f"{where}: decoded must be {{'length': n, 'end': its last min(16, n) characters}}")
            elif d["length"] > 4 * len(text) + 64:
                problems.append(f"{where}: decoded is implausibly long for the text")
    return problems


def _tokenizer_file(path: str, family: str, source: str, corpus: list[str],
                    long_corpus: dict[str, str]) -> tuple[int | None, list[str]]:
    doc, problems = _tok_json(path)
    if doc is None:
        return None, problems
    gguf = source == "gguf"
    problems += _keys_problems(path, doc, TOKENIZER_HEAD_KEYS, ("eog", "llama_cpp") if gguf else (), TOKENIZER_TAIL_KEYS)
    if problems:
        return None, problems
    if (doc["kind"], doc["family"], doc["source"]) != ("tokenizer", family, source):
        problems.append(f"{path}: kind, family and source must be 'tokenizer', {family!r}, {source!r}")
    n_vocab = doc["n_vocab"] if _is_int(doc["n_vocab"]) and doc["n_vocab"] > 0 else None
    if n_vocab is None:
        problems.append(f"{path}: n_vocab must be a positive integer")
    names = [c.get("case") if isinstance(c, dict) else None for c in doc["cases"]] if isinstance(doc["cases"], list) else None
    if names != corpus:
        problems.append(f"{path}: the cases must be the corpus cases, in corpus order")
        return n_vocab, problems
    decoded = not family.startswith("llamacpp_")
    for c in doc["cases"]:
        where = f"{path}: case {c['case']}"
        head = ("case", "ids", "ids_add_special") + (("decoded",) if decoded else ())
        problems += _keys_problems(where, c, head)
        for k in ("ids", "ids_add_special"):
            if k in c:
                problems += _ids_problems(f"{where}: {k}", c[k], n_vocab)
        if decoded and not isinstance(c.get("decoded"), str):
            problems.append(f"{where}: decoded must be a string")
    problems += _long_cases_problems(path, doc, long_corpus, n_vocab, decoded)
    return n_vocab, problems


CHAT_CASE_HEAD = ("name", "description", "messages", "add_generation_prompt")


def _chat_file(path: str, family: str, source: str, n_vocab: int | None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    doc, problems = _tok_json(path)
    if doc is None:
        return {}, problems
    problems += _keys_problems(path, doc, CHAT_HEAD_KEYS, ("llama_cpp",) if source == "gguf" else (), CHAT_TAIL_KEYS)
    if problems:
        return {}, problems
    if (doc["kind"], doc["family"], doc["source"]) != ("chat", family, source):
        problems.append(f"{path}: kind, family and source must be 'chat', {family!r}, {source!r}")
    cases: dict[str, dict[str, Any]] = {}
    for c in doc["cases"] if isinstance(doc["cases"], list) else []:
        name = c.get("name") if isinstance(c, dict) else None
        where = f"{path}: case {name}"
        if not isinstance(name, str) or name in cases:
            problems.append(f"{where}: a missing or duplicate name")
            continue
        cases[name] = c
        if "error" in c:
            problems += _keys_problems(where, c, CHAT_CASE_HEAD + ("error",))
            err = c.get("error")
            if not isinstance(err, dict) or tuple(err) != ("kind", "message") or err["kind"] != "InvalidInput":
                problems.append(f"{where}: error must be {{'kind': 'InvalidInput', 'message': str}}")
            continue
        problems += _keys_problems(where, c, CHAT_CASE_HEAD + ("text", "parse_special", "plain"))
        if problems:
            continue
        msgs = c["messages"]
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and tuple(m) == ("role", "content") for m in msgs):
            problems.append(f"{where}: messages must be a non-empty list of {{role, content}}")
            continue
        if not isinstance(c["text"], str):
            problems.append(f"{where}: text must be a string")
        ps, plain = c["parse_special"], c["plain"]
        if not isinstance(ps, dict) or tuple(ps) != ("ids",):
            problems.append(f"{where}: parse_special must be {{'ids': [...]}}")
        else:
            problems += _ids_problems(f"{where}: parse_special", ps["ids"], n_vocab)
        nonchar = any(0xFDD0 <= ord(ch) <= 0xFDEF for m in msgs for ch in m["content"])
        if nonchar:
            if plain != {"error": "InvalidInput"}:
                problems.append(f"{where}: a noncharacter in a content: plain must be {{'error': 'InvalidInput'}}")
        elif not isinstance(plain, dict) or tuple(plain) != ("ids",):
            problems.append(f"{where}: plain must be {{'ids': [...]}}")
        else:
            problems += _ids_problems(f"{where}: plain", plain["ids"], n_vocab)
    return cases, problems


def _fallbacks_problems(fpath: str, chats: dict[tuple[str, str], dict[str, dict[str, Any]]]) -> list[str]:
    """fallbacks.json: every case equals the case of the chat file it copies; every definition of
    FALLBACK_TEMPLATES whose model template has a chat file has cases and its template's SHA-256."""
    doc, problems = _tok_json(fpath)
    if doc is None:
        return problems
    more = _keys_problems(fpath, doc, FALLBACKS_KEYS)
    if more:
        return problems + more
    if doc["kind"] != "fallbacks":
        problems.append(f"{fpath}: kind must be 'fallbacks'")
    targets = {d: (fam, src) for d, fam, src in FALLBACK_TEMPLATES}
    templates = doc["templates"]
    if not isinstance(templates, dict) or not all(
            isinstance(v, dict) and tuple(v) == ("sha256",) and isinstance(v["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", v["sha256"]) for v in templates.values()):
        problems.append(f"{fpath}: templates must be {{definition: {{'sha256': hex}}}}")
        templates = {}
    seen = set()
    for c in doc["cases"] if isinstance(doc["cases"], list) else []:
        where = f"{fpath}: case {c.get('definition') if isinstance(c, dict) else c}/{c.get('name') if isinstance(c, dict) else ''}"
        head = ("definition", "family", "source", "name", "messages", "add_generation_prompt")
        more = _keys_problems(where, c, head, ("text", "error"))
        problems += more
        if more or ("text" in c) == ("error" in c):
            if not more:
                problems.append(f"{where}: exactly one of text and error")
            continue
        if c["definition"] not in targets:
            problems.append(f"{where}: unknown definition")
            continue
        if (c["family"], c["source"]) != targets[c["definition"]]:
            problems.append(f"{where}: {c['definition']}'s fallback is tested against "
                            f"{targets[c['definition']][0]}/chat_{targets[c['definition']][1]}.json")
            continue
        seen.add(c["definition"])
        ref = chats.get((c["family"], c["source"]), {}).get(c["name"])
        if ref is None:
            problems.append(f"{where}: no such case in {c['family']}/chat_{c['source']}.json")
        elif ref["messages"] != c["messages"] or ref["add_generation_prompt"] != c["add_generation_prompt"] \
                or ref.get("text") != c.get("text") or ref.get("error") != c.get("error"):
            problems.append(f"{where}: differs from {c['family']}/chat_{c['source']}.json")
    for d, fam, src in FALLBACK_TEMPLATES:
        if (fam, src) in chats and d not in seen:
            problems.append(f"{fpath}: no cases for {d}, although {fam}/chat_{src}.json exists")
    if isinstance(templates, dict) and sorted(templates) != sorted(seen):
        problems.append(f"{fpath}: templates must name exactly the definitions with cases ({sorted(seen)})")
    return problems


def fallback_sources_problems(tokenizer_dir: str, spec_path: str, chat_fallbacks_path: str) -> list[str]:
    """The fallback texts in their three places (§3.14) agree: pipelines.md §2.4 (where the generator
    takes them from), the test-data copy chat_fallbacks.json (where the consumer test takes them
    from) and the SHA-256 of each text in fallbacks.json (what the expected values were made with)."""
    try:
        with open(spec_path, encoding="utf-8") as fh:
            spec_text = fh.read()
        with open(chat_fallbacks_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as e:
        return [f"unreadable: {e}"]
    problems = chat_fallbacks_problems(spec_text, data, chat_fallbacks_path)
    if problems:
        return problems
    spec = spec_fallback_templates(spec_text)
    fpath = os.path.join(tokenizer_dir, "fallbacks.json")
    doc, more = _tok_json(fpath)
    if doc is None or not isinstance(doc.get("templates"), dict):
        return more or [f"{fpath}: no templates"]
    for d, t in doc["templates"].items():
        if d in spec and t != {"sha256": sha256_text(spec[d])}:
            problems.append(f"{fpath}: {d}'s fallback in pipelines.md 2.4 changed since the file was generated "
                            "(rerun gen_tokenizer.py)")
    return problems


def validate_tokenizer_dir(path: str) -> list[str]:
    """Everything under fixtures/small/tokenizer/ (§3.14): the corpus, every family's tokenizer and
    chat files with their keys, layout and ids, the long cases, the fallbacks against the chat files;
    no other files."""
    files = list_files(path)
    corpus_doc, problems = _tok_json(os.path.join(path, "corpus.json")) if "corpus.json" in files else (None, [f"{path}/corpus.json: missing"])
    if corpus_doc is None:
        return problems
    problems += _keys_problems(os.path.join(path, "corpus.json"), corpus_doc, TOKENIZER_CORPUS_KEYS)
    corpus = []
    for c in corpus_doc.get("cases", []):
        problems += _keys_problems(f"{path}/corpus.json: case", c, TOKENIZER_CORPUS_CASE_KEYS)
        if isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("text"), str):
            corpus.append(c["name"])
    long_corpus: dict[str, str] = {}
    for c in corpus_doc.get("long_cases", []) if isinstance(corpus_doc.get("long_cases"), list) else []:
        more = _keys_problems(f"{path}/corpus.json: long case", c, TOKENIZER_LONG_CASE_KEYS)
        problems += more
        if more or not isinstance(c["name"], str) or not isinstance(c["purpose"], str):
            continue
        try:
            long_corpus[c["name"]] = long_case_text(c["construction"])
        except ValueError as e:
            problems.append(f"{path}/corpus.json: long case {c['name']}: {e}")
    if not isinstance(corpus_doc.get("long_cases"), list) or not corpus_doc["long_cases"]:
        problems.append(f"{path}/corpus.json: long_cases must be a non-empty list")
    if len(set(corpus) | set(long_corpus)) != len(corpus) + len(long_corpus):
        problems.append(f"{path}/corpus.json: duplicate case names")
    chats: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    families = sorted({rel.split("/")[0] for rel in files if rel.count("/") == 1})
    for rel in files:
        parts = rel.split("/")
        ok = (len(parts) == 1 and rel in ("corpus.json", "fallbacks.json")) or (
            len(parts) == 2 and parts[1] in ("hf.json", "gguf.json", "chat_hf.json", "chat_gguf.json"))
        if not ok:
            problems.append(f"{path}/{rel}: not a file of the tokenizer fixtures (§3.14)")
    for fam in families:
        if not re.fullmatch(r"[a-z0-9_]+", fam):
            problems.append(f"{path}/{fam}: family names are [a-z0-9_]")
        for source in TOKENIZER_SOURCES:
            tok_rel, chat_rel = f"{fam}/{source}.json", f"{fam}/chat_{source}.json"
            n_vocab = None
            if tok_rel in files:
                n_vocab, more = _tokenizer_file(os.path.join(path, tok_rel), fam, source, corpus, long_corpus)
                problems += more
            elif not os.path.isfile(os.path.join(path, fam, "hf.json")) and not os.path.isfile(os.path.join(path, fam, "gguf.json")):
                problems.append(f"{path}/{fam}: neither hf.json nor gguf.json")
            if chat_rel in files:
                if tok_rel not in files:
                    problems.append(f"{path}/{chat_rel}: no {source}.json next to it")
                cases, more = _chat_file(os.path.join(path, chat_rel), fam, source, n_vocab)
                problems += more
                chats[(fam, source)] = cases
    if "fallbacks.json" in files:
        problems += _fallbacks_problems(os.path.join(path, "fallbacks.json"), chats)
    else:
        problems.append(f"{path}/fallbacks.json: missing")
    return problems


# ---------------------------------------------------------------------------------------------
# Sampler fixtures (docs/testing-strategy.md §3.15), in `fixtures/small/sampler/`:
# <case>.{json,safetensors} and validation.json.

SAMPLER_SCHEMA_VERSION = 1
SAMPLER_CASE_KEYS = ("schema_version", "kind", "case", "description", "n_vocab", "tensors", "tokens", "notes",
                     "reference", "runs", "generator")
SAMPLER_PARAM_KEYS = ("temperature", "top_k", "top_p", "min_p", "repeat_penalty", "repeat_last_n")
SAMPLER_RUN_HEAD = ("name", "sampler", "params", "seed", "step", "expect")
SAMPLER_TRACE_KEYS = ("greedy", "top_k", "top_p", "min_p", "u53", "exact_boundary")
SAMPLER_VALIDATION_KEYS = ("schema_version", "kind", "description", "cases", "generator")


def _sampler_params_problems(where: str, p: Any) -> list[str]:
    if not isinstance(p, dict) or tuple(p) != SAMPLER_PARAM_KEYS:
        return [f"{where}: params must have exactly the keys {list(SAMPLER_PARAM_KEYS)}"]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    # temperature: exactly 0 or in [1e-6, 100] (pipelines.md §2.1).
    ok = (num(p["temperature"]) and (p["temperature"] == 0 or 1e-6 <= p["temperature"] <= 100) and _is_int(p["top_k"]) and 0 <= p["top_k"] <= 1_048_576
          and num(p["top_p"]) and 0 <= p["top_p"] <= 1 and num(p["min_p"]) and 0 <= p["min_p"] <= 1
          and num(p["repeat_penalty"]) and 0 < p["repeat_penalty"] <= 100
          and _is_int(p["repeat_last_n"]) and 0 <= p["repeat_last_n"] <= 1_048_576)
    return [] if ok else [f"{where}: a parameter is outside pipelines.md §2.1's range"]


def _sampler_case(json_path: str) -> list[str]:
    doc, problems = _tok_json_plain(json_path)
    if doc is None:
        return problems
    problems += _keys_problems(json_path, doc, SAMPLER_CASE_KEYS)
    if problems:
        return problems
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if doc["schema_version"] != SAMPLER_SCHEMA_VERSION or doc["kind"] != "sampler" or doc["case"] != stem:
        problems.append(f"{json_path}: schema_version, kind or case is wrong (case must be {stem!r})")
    n = doc["n_vocab"]
    if not _is_int(n) or n < 1:
        return problems + [f"{json_path}: n_vocab must be a positive integer"]
    if doc["tensors"] != [{"name": "logits", "dtype": "F32", "shape": [n]}]:
        problems.append(f"{json_path}: tensors must be one F32 'logits' of shape [n_vocab]")
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_safetensors_header(st_path)
    except (FixtureError, OSError) as e:
        return problems + [str(e)]
    if set(header) != {"logits"} or header["logits"]["dtype"] != "F32" or header["logits"]["shape"] != [n]:
        problems.append(f"{st_path}: must hold exactly 'logits', F32 [{n}]")
    else:
        problems += subnormal_problems(st_path, header)
    problems += _ids_problems(f"{json_path}: tokens", doc["tokens"], n)
    names = set()
    for r in doc["runs"] if isinstance(doc["runs"], list) else []:
        where = f"{json_path}: run {r.get('name') if isinstance(r, dict) else r}"
        problems += _keys_problems(where, r, SAMPLER_RUN_HEAD, ("trace", "description"))
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or r["name"] in names:
            problems.append(f"{where}: a missing or duplicate name")
            continue
        names.add(r["name"])
        if r.get("sampler") not in ("standard", "greedy"):
            problems.append(f"{where}: sampler must be 'standard' or 'greedy'")
        problems += _sampler_params_problems(where, r.get("params"))
        if not (_is_int(r.get("seed")) and 0 <= r["seed"] < 2**64 and _is_int(r.get("step")) and r["step"] >= 0):
            problems.append(f"{where}: seed must be in [0, 2^64), step non-negative")
        e = r.get("expect")
        if e == {"error": "Internal"}:
            if "trace" in r:
                problems.append(f"{where}: an error run has no trace")
        elif isinstance(e, dict) and tuple(e) == ("id",) and _is_int(e["id"]) and 0 <= e["id"] < n:
            if not isinstance(r.get("trace"), dict) or tuple(r["trace"]) != SAMPLER_TRACE_KEYS:
                problems.append(f"{where}: trace must have the keys {list(SAMPLER_TRACE_KEYS)}")
        else:
            problems.append(f"{where}: expect must be {{'id': 0 <= id < n_vocab}} or {{'error': 'Internal'}}")
    if not names:
        problems.append(f"{json_path}: no runs")
    return problems


def _tok_json_plain(path: str) -> tuple[dict[str, Any] | None, list[str]]:
    """A fixture in the layout of tokenizer_fixture_text, without §3.14's `versions` rule."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        doc = json.loads(text)
    except (OSError, ValueError) as e:
        return None, [f"{path}: unreadable: {e}"]
    if not isinstance(doc, dict):
        return None, [f"{path}: not a JSON object"]
    if text != tokenizer_fixture_text(doc):
        return doc, [f"{path}: not in the fixture layout (rerun the generator)"]
    return doc, []


def validate_sampler_dir(path: str) -> list[str]:
    """Everything under fixtures/small/sampler/ (§3.15): case pairs and validation.json; no other files."""
    files = list_files(path)
    problems = []
    present = set(files)
    for rel in files:
        stem, ext = os.path.splitext(rel)
        if rel == "validation.json":
            doc, more = _tok_json_plain(os.path.join(path, rel))
            problems += more
            if doc is not None:
                problems += _keys_problems(os.path.join(path, rel), doc, SAMPLER_VALIDATION_KEYS)
                for c in doc.get("cases", []):
                    where = f"{path}/{rel}: case {c.get('name') if isinstance(c, dict) else c}"
                    problems += _keys_problems(where, c, ("name", "request", "expect"))
                    if isinstance(c, dict):
                        e = c.get("expect")
                        if not (e == "ok" or (isinstance(e, dict) and tuple(e) == ("error", "pointer")
                                              and e["error"] == "InvalidInput" and isinstance(e["pointer"], str))):
                            problems.append(f"{where}: expect must be 'ok' or {{'error': 'InvalidInput', 'pointer'}}")
        elif "/" in rel or ext not in (".json", ".safetensors"):
            problems.append(f"{path}/{rel}: only <case>.json, <case>.safetensors and validation.json belong in sampler/")
        elif ext == ".json":
            if stem + ".safetensors" not in present:
                problems.append(f"{path}/{rel}: no {stem}.safetensors next to it")
            else:
                problems += _sampler_case(os.path.join(path, rel))
        elif stem + ".json" not in present:
            problems.append(f"{path}/{rel}: no {stem}.json next to it")
    return problems
