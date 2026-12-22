#!/usr/bin/env python3
"""Checks the committed reference fixtures in fixtures/small/ (docs/testing-strategy.md §3).

- Size budget: each fixture (a case's `.safetensors` and `.json` together) under 1 MiB, everything
  under fixtures/small/ under 50 MiB.
- Every sidecar under fixtures/small/ops/ follows the schema and matches its safetensors header
  (names, dtypes, shapes, data offsets), and every `.safetensors` file has a sidecar. Schema version
  3 (§3.11, the transformer ops and the model-scale matmul cases) adds `output_tolerances` (keys
  naming outputs, tolerances that differ from `tolerance`) and `scale` tensors: `scale_<output>`,
  F32 with the output's shape, in the file but in no tensor list.
- Every gradient sidecar under fixtures/small/grads/<op>/ follows op sidecar schema version 2
  (§3.6: keys and their order, `mask` and `running_stats` only where allowed, upstream and gradient
  names, dtypes and shapes) and matches its safetensors header.
- Every model under fixtures/small/models/<model>/ (§3.1, §3.5): `model.safetensors` holds exactly
  the params of `model.graph.json` (F32, declared shapes), and every case sidecar follows the model
  schema, names the graph's inputs and outputs in order and matches its safetensors header.
- Every session model under fixtures/small/models/<model>/ (a graph with `state`; §3.5, model case
  schema version 3): its graphs (`model.graph.json` and other `*.graph.json`, one per KV cache dtype,
  with the same inputs, outputs and params and state entries that differ only in their dtype),
  `model.safetensors` as for models, and every case: keys and their order, the graph it names, the
  compute dtype `f32`, the KV cache dtype against that graph's state, `state_dims` naming exactly
  the symbols of the state shapes, the tolerance of testing-strategy.md §2's "Tiny LLMs" row for its
  cache dtype, and steps whose `past` is the sum of the earlier steps' `seq`, whose inputs and
  outputs are the graph's (as `<step>.<name>`, in order, `past` as I64 [1]) and match the
  safetensors header; no other files.
- Every initial-value sidecar under fixtures/small/init/<kind>/ (§3.9): schema, fans of its role,
  tolerance, one `values` tensor with the param's shape.
- Every training-mode model under fixtures/small/training/<model>/ (§3.10): graph and weights as for
  models, and every case follows model case schema version 2 (running statistics, dropout masks,
  upstream gradients and the gradients of the trainable params) and matches its safetensors header.
- Every training component sidecar under fixtures/small/train/<component>/ (§3.7): schema, the
  component and its config's kind and fields, the tensor names of the component (the optimizers'
  state names of training.md §5.2), the losses' prediction and target (f32 of the same shape, or
  logits [B, C] with i64 class indices [B]), the tolerance of §2, and for schedules one value per
  step and no tensors.
- Every quant sidecar under fixtures/small/quant/<kernel>/ (§3.12, quant sidecar schema version 1):
  keys and their order, kernel and type, the tolerance of quantization.md §6, the tensors per kernel
  in order with their roles, `blocks` as u8 [rows, rows · row_bytes] for the named type (formats.md
  §2.2), the shapes and dtypes of `x`, `bias`, `ids`, `expected` and `scale_expected`, and each
  tensor against the safetensors header.
- Every GGUF test file under fixtures/small/gguf/ (§3.12, GGUF expectation schema version 1) has its
  expectation, which follows the schema and agrees with tools/reference/ggmllib.py's reader (written
  from formats.md §2.4): the error kind and context of a malformed file, or the version, alignment,
  data offset, metadata and tensors of a valid one. Expectations of real files (`real_*.json`) have no
  `.gguf` next to them and are checked against the schema only.
- The tiny LLM fixtures under fixtures/small/llm/ (§3.13, schema version 1): `tiny.json` (keys and
  their order, models, formats, prompts with ids in the vocabulary, the tolerances), each listed
  model's `model.json`, and every `torch_<format>_kv<cache>` and `llamacpp_<format>` case: keys,
  model, case name agreeing with format and cache, the tolerance or rule of `tiny.json`, prompts in
  `tiny.json`'s order, and logits, tokens and gaps with the shapes and dtypes of §3.13 against the
  safetensors header; sidecars in canonical form; no other files. The Llama-3.2-1B reference under
  fixtures/small/llama32_1b/ (§3.13), once committed: one case pair per run of gen_llama32_ref.py,
  keys, run name, and per prompt the token ids, logits, log-sum-exp and tokens with their shapes.
- The Llama-3-8B exit reference under fixtures/small/llama3_8b/ (§3.16, schema version 1): `suite.json`
  (keys, the threshold against its rule, every candidate's ids, tokens, gaps and EOG steps, the
  selection rule of #151 D2 applied to the candidates), and per selected prompt the llama.cpp case
  pair (keys, text and ids as in the suite, the clear ranks, logits F32 [vocab], tokens I64 and gaps
  F32 [n_predict] against the header and the suite, every gap at least the threshold) and the f64
  case pair `<name>_f64` (keys, logits F32 [vocab], the suite's cosine bound); no other files.
- The tokenizer and chat-template fixtures under fixtures/small/tokenizer/ (§3.14, schema version 1):
  the corpus, each family's tokenizer files (keys and their order, the corpus cases in order, ids
  below n_vocab, the long cases' run-length ids and decoded summary) and chat files (keys, each
  case's text and ids in both content modes, or the template's error; InvalidInput by default for a
  noncharacter in a content), the fallbacks against the chat cases they copy, the fallback texts
  of pipelines.md 2.4 against crates/polypous-pipelines/tests/data/chat_fallbacks.json and the
  SHA-256 in fallbacks.json, the file layout; no other files.
- The sampler fixtures under fixtures/small/sampler/ (§3.15, schema version 1): each case's keys,
  its F32 logits against the safetensors header, session tokens and chosen ids below n_vocab,
  every run's parameters within pipelines.md §2.1's ranges, and validation.json; no other files.
- No float tensor anywhere holds a subnormal value.

Standard library only (no PyTorch), so it runs in CI without setup. Exit status 0 if clean, 1 otherwise.
The helpers live in tools/reference/fixturelib.py.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "reference"))

import fixturelib  # noqa: E402
import ggmllib  # noqa: E402

U8 = {"U8": 1}
SPEC_PIPELINES = os.path.join(REPO, "docs", "specs", "pipelines.md")
CHAT_FALLBACKS = os.path.join(REPO, "crates", "polypous-pipelines", "tests", "data", "chat_fallbacks.json")


def validate_quant_case(json_path: str) -> list[str]:
    """A quant sidecar against its schema and safetensors file, plus the subnormal check."""
    problems = ggmllib.quant_sidecar_problems(json_path, lambda p: fixturelib.read_safetensors_header(p, U8))
    if problems:
        return problems
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    return fixturelib.subnormal_problems(st_path, fixturelib.read_safetensors_header(st_path, U8))


def check_gguf(root: str, files: list[str]) -> list[str]:
    """fixtures/small/gguf/: `<case>.gguf` + `<case>.json`, or `real_<name>.json` alone."""
    problems = []
    present = set(files)
    for rel in files:
        if not rel.startswith("gguf/"):
            continue
        stem, ext = os.path.splitext(rel)
        base = os.path.basename(stem)
        if rel.count("/") != 1 or ext not in (".gguf", ".json"):
            problems.append(f"{rel}: only <case>.gguf and <case>.json files belong directly in gguf/")
        elif ext == ".gguf" and stem + ".json" not in present:
            problems.append(f"{rel}: no expectation (.json)")
        elif ext == ".gguf" and base.startswith(ggmllib.REAL_PREFIX):
            problems.append(f"{rel}: real files are manifest entries, not committed")
        elif ext == ".json":
            real = base.startswith(ggmllib.REAL_PREFIX)
            if not real and stem + ".gguf" not in present:
                problems.append(f"{rel}: no .gguf file next to the expectation")
                continue
            problems += ggmllib.gguf_expectation_problems(os.path.join(root, rel), None if real else os.path.join(root, stem + ".gguf"))
    return problems


SESSION_SCHEMA_VERSION = 3
SESSION_SIDECAR_KEYS = (
    "schema_version", "model", "case", "description", "graph", "compute_dtype", "kv_cache", "state_dims",
    "steps", "tolerance", "reference", "notes", "seed", "generator", "versions",
)
SESSION_STEP_KEYS = ("name", "past", "seq", "inputs", "outputs")
# testing-strategy.md §2, "Tiny LLMs vs PyTorch f64, compute f32", by KV cache dtype.
SESSION_TOLERANCES = {
    "f32": {"exact": False, "atol": 3e-4, "rtol": 1e-4},
    "f16": {"exact": False, "atol": 2e-2, "rtol": 1e-3},
}


def is_session_model(model_dir: str) -> bool:
    """Whether a model directory holds a session model: its graph declares state."""
    graph, _ = fixturelib.read_sidecar(os.path.join(model_dir, fixturelib.MODEL_GRAPH))
    return isinstance(graph, dict) and bool(graph.get("state"))


def state_symbols(graph: dict) -> set[str]:
    return {d for e in graph.get("state", []) if isinstance(e, dict) for d in e.get("shape", []) if isinstance(d, str)}


def validate_session_case(json_path: str, graphs: dict[str, dict]) -> list[str]:
    sidecar, text = fixturelib.read_sidecar(json_path)
    if sidecar is None:
        return [text or f"{json_path}: cannot read"]
    if not isinstance(sidecar, dict) or tuple(sidecar.keys()) != SESSION_SIDECAR_KEYS:
        keys = list(sidecar.keys()) if isinstance(sidecar, dict) else sidecar
        return [f"{json_path}: keys {keys} differ from the schema {list(SESSION_SIDECAR_KEYS)}"]
    problems: list[str] = []
    if sidecar["schema_version"] != SESSION_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sidecar['schema_version']!r} is not {SESSION_SCHEMA_VERSION}")
    if text != fixturelib.canonical_json(sidecar):
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sidecar["case"] != stem:
        problems.append(f"{json_path}: case {sidecar['case']!r} does not match the file name")
    if sidecar["model"] != os.path.basename(os.path.dirname(json_path)):
        problems.append(f"{json_path}: model {sidecar['model']!r} does not match the directory name")
    graph = graphs.get(sidecar["graph"]) if isinstance(sidecar["graph"], str) else None
    if graph is None:
        return problems + [f"{json_path}: graph {sidecar['graph']!r} is not a graph of the model"]
    if sidecar["compute_dtype"] != "f32":
        problems.append(f"{json_path}: compute_dtype {sidecar['compute_dtype']!r} is not f32")
    kv = sidecar["kv_cache"]
    if kv not in SESSION_TOLERANCES:
        return problems + [f"{json_path}: kv_cache {kv!r} is not one of {list(SESSION_TOLERANCES)}"]
    cache_dtypes = {e.get("dtype") for e in graph["state"]}
    if cache_dtypes != {"float" if kv == "f32" else kv}:
        problems.append(f"{json_path}: kv_cache {kv} but the graph's state dtypes are {sorted(cache_dtypes)}")
    if sidecar["tolerance"] != SESSION_TOLERANCES[kv]:
        problems.append(f"{json_path}: tolerance {sidecar['tolerance']} is not {SESSION_TOLERANCES[kv]} (testing-strategy.md §2)")
    dims = sidecar["state_dims"]
    if not (isinstance(dims, dict) and set(dims) == state_symbols(graph)
            and all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in dims.values())):
        problems.append(f"{json_path}: state_dims {dims!r} must give an int >= 1 for exactly the symbols {sorted(state_symbols(graph))}")
    steps = sidecar["steps"]
    if not (isinstance(steps, list) and steps and all(isinstance(t, dict) and tuple(t) == SESSION_STEP_KEYS for t in steps)):
        return problems + [f"{json_path}: steps must be a non-empty list of objects with keys {list(SESSION_STEP_KEYS)}"]
    flat: dict[str, list] = {"inputs": [], "outputs": []}
    past = 0
    names = set()
    for t in steps:
        name = t["name"]
        if not isinstance(name, str) or not name or "." in name or name in names:
            problems.append(f"{json_path}: step name {name!r} is empty, has a '.' or repeats")
        names.add(name)
        if t["past"] != past:
            problems.append(f"{json_path}: step {name!r} has past {t['past']!r}, the earlier steps' seq sum to {past}")
        if not (isinstance(t["seq"], int) and not isinstance(t["seq"], bool) and t["seq"] >= 1):
            problems.append(f"{json_path}: step {name!r} has seq {t['seq']!r}")
            continue
        past += t["seq"]
        for role in ("inputs", "outputs"):
            entries = t[role]
            got = [e.get("name") for e in entries] if isinstance(entries, list) and all(isinstance(e, dict) for e in entries) else None
            want = [f"{name}.{e['name']}" for e in graph[role]]
            if got != want:
                problems.append(f"{json_path}: step {name!r} {role} {got} differ from the graph's (as {want})")
                continue
            flat[role] += entries
        for entry in t["inputs"] if isinstance(t["inputs"], list) else []:
            if isinstance(entry, dict) and entry.get("name") == f"{name}.past" and (entry.get("dtype"), entry.get("shape")) != ("i64", [1]):
                problems.append(f"{json_path}: {entry['name']} must be i64 [1]")
    if isinstance(dims, dict) and isinstance(dims.get("max_ctx"), int) and past > dims["max_ctx"]:
        problems.append(f"{json_path}: the steps write {past} positions, more than max_ctx {dims['max_ctx']}")
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = fixturelib.read_safetensors_header(st_path)
    except (OSError, fixturelib.FixtureError) as e:
        return problems + [str(e)]
    problems += fixturelib.entry_problems(json_path, st_path, flat, header, ("inputs", "outputs"))
    return problems + fixturelib.subnormal_problems(st_path, header)


def validate_session_model_dir(model_dir: str) -> list[str]:
    """Checks a session model directory (see the module docstring)."""
    graphs: dict[str, dict] = {}
    problems: list[str] = []
    names = sorted(os.listdir(model_dir))
    for name in names:
        if name.endswith(".graph.json"):
            graph, text = fixturelib.read_sidecar(os.path.join(model_dir, name))
            if not isinstance(graph, dict) or not isinstance(graph.get("state"), list) or not graph["state"]:
                problems.append(f"{model_dir}/{name}: not a graph with state ({text or 'no state'})")
                continue
            graphs[name] = graph
    main, problems_main = fixturelib.read_model_graph(model_dir)
    problems += problems_main
    if main is None:
        return problems
    problems += fixturelib.validate_model_weights(model_dir, main)
    strip = lambda g: {k: v for k, v in g.items() if k != "state"}  # noqa: E731
    for name, graph in graphs.items():
        same_state = [(e.get("name"), e.get("shape")) for e in graph["state"]] == [(e.get("name"), e.get("shape")) for e in main["state"]]
        if strip(graph) != strip(main) or not same_state:
            problems.append(f"{model_dir}/{name}: differs from {fixturelib.MODEL_GRAPH} in more than the state dtypes")
    cases = 0
    for name in names:
        path = os.path.join(model_dir, name)
        stem, ext = os.path.splitext(name)
        if name in graphs or name == fixturelib.MODEL_WEIGHTS:
            continue
        if os.path.isdir(path) or ext not in (".json", ".safetensors") or "." in stem:
            problems.append(f"{path}: unexpected file in a model directory")
        elif ext == ".json":
            cases += 1
            problems += validate_session_case(path, graphs)
        elif stem + ".json" not in names:
            problems.append(f"{path}: no JSON sidecar")
    if cases == 0:
        problems.append(f"{model_dir}: no cases")
    return problems


def check(root: str) -> list[str]:
    problems = fixturelib.check_sizes(root)
    files = fixturelib.list_files(root)
    present = set(files)
    problems += check_gguf(root, files)
    if any(rel.startswith("llm/") for rel in files):
        problems += fixturelib.validate_llm_dir(os.path.join(root, "llm"))
    if any(rel.startswith("llama32_1b/") for rel in files):
        problems += fixturelib.validate_llama32_dir(os.path.join(root, "llama32_1b"))
    if any(rel.startswith("llama3_8b/") for rel in files):
        problems += fixturelib.validate_llama3_8b_dir(os.path.join(root, "llama3_8b"))
    if any(rel.startswith("tokenizer/") for rel in files):
        problems += fixturelib.validate_tokenizer_dir(os.path.join(root, "tokenizer"))
        problems += fixturelib.fallback_sources_problems(os.path.join(root, "tokenizer"), SPEC_PIPELINES, CHAT_FALLBACKS)
    if any(rel.startswith("sampler/") for rel in files):
        problems += fixturelib.validate_sampler_dir(os.path.join(root, "sampler"))
    for area, validate in (("models", fixturelib.validate_model_dir), ("training", fixturelib.validate_training_dir)):
        dirs = sorted({rel.split("/")[1] for rel in files if rel.startswith(area + "/") and rel.count("/") >= 2})
        for model in dirs:
            model_dir = os.path.join(root, area, model)
            if area == "models" and is_session_model(model_dir):
                problems += validate_session_model_dir(model_dir)
            else:
                problems += validate(model_dir)
    for rel in files:
        stem, ext = os.path.splitext(rel)
        area = rel.split("/", 1)[0]
        if area in ("gguf", "llm", "llama32_1b", "llama3_8b", "tokenizer", "sampler"):
            continue
        if area == "quant":
            if ext == ".json":
                if rel.count("/") != 2:
                    problems.append(f"{rel}: not in quant/<kernel>/")
                else:
                    problems += validate_quant_case(os.path.join(root, rel))
            elif ext != ".safetensors" or rel.count("/") != 2:
                problems.append(f"{rel}: only <case>.json and <case>.safetensors files belong in quant/<kernel>/")
            elif stem + ".json" not in present:
                problems.append(f"{rel}: no JSON sidecar")
            continue
        if area in ("models", "training"):
            if rel.count("/") < 2:
                problems.append(f"{rel}: a file directly in {area}/ (expected {area}/<model>/)")
            continue
        if ext == ".json" and area == "train":
            if rel.count("/") != 2:
                problems.append(f"{rel}: not in train/<component>/")
            else:
                problems += fixturelib.validate_train_case(os.path.join(root, rel))
            continue
        if ext == ".json" and area == "init":
            if rel.count("/") != 2:
                problems.append(f"{rel}: not in init/<kind>/")
            else:
                problems += fixturelib.validate_init_case(os.path.join(root, rel))
            continue
        if ext == ".json" and rel.startswith("ops/"):
            problems += fixturelib.validate_case(os.path.join(root, rel))
        elif ext == ".json" and rel.startswith("grads/"):
            if rel.count("/") != 2:
                problems.append(f"{rel}: not in grads/<op>/")
            else:
                problems += fixturelib.validate_grad_case(os.path.join(root, rel))
        elif ext == ".safetensors" and stem + ".json" not in present:
            problems.append(f"{rel}: no JSON sidecar")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.path.join(REPO, "fixtures", "small"))
    args = parser.parse_args(argv)
    problems = check(args.root)
    for line in problems:
        print(f"::error::{line}" if os.environ.get("GITHUB_ACTIONS") else f"error: {line}")
    if problems:
        return 1
    sizes = fixturelib.fixture_sizes(args.root)
    print(f"ok: {len(sizes)} fixtures, {sum(sizes.values())} bytes, largest {max(sizes.values(), default=0)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
