#!/usr/bin/env python3
"""Reference of Llama-3.2-1B in its 16-bit HF weights (owner decision D2; docs/testing-strategy.md §3.13).

    python tools/reference/gen_llama32_ref.py --model <HF dir of meta-llama/Llama-3.2-1B>
    python tools/reference/gen_llama32_ref.py --model <dir> --check   # regenerate and compare

The model is not hosted (its license puts conditions on redistribution, and it is gated): download
it from its source (for example `huggingface-cli download meta-llama/Llama-3.2-1B --local-dir DIR`
with an account that accepted the license). The script reads `config.json`, `model.safetensors`
and the tokenizer from that directory, records each file's SHA-256, and writes three runs of
transformers' own LlamaForCausalLM into `fixtures/small/llama32_1b/`:

- `f64_kvf32`: in f64 (the reference),
- `f64_kvf16`: in f64 with the keys (after RoPE) and values rounded to f16, as an f16 KV cache stores them,
- `f32_kvf32`: in f32 (what an f32 implementation gets; evidence for the tolerance).

Each run holds, per prompt of `fixtures/small/llm/tiny.json` (the tiny models' prompts, tokenized
with the model's own tokenizer, BOS first), the 32 greedy tokens of that run and the logits of
every prompt position and every greedy step at a fixed set of token ids (`ids_<prompt>`: the
union of the f64 reference's top-8 of every row and the prompt and greedy tokens), with the
log-sum-exp of each full row. The full rows (128,256 logits) don't fit the fixture budget. RoPE
angles are computed in f64 as graph-ir.md §3.4.1 says (transformers computes them in f32). Needs
about 11 GB of RAM for the f64 runs.

The same code runs on any Llama-family HF directory: `test_gen_llama32_ref.py` runs it on the tiny
models of gen_llm_tiny.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402

# The CPU-independent configuration of gen_llm_tiny.py, before torch is imported (as a program only).
ENV_CONFLICTS = fixturelib.pin_torch_cpu_environment() if __name__ == "__main__" else []

import gen_llm_tiny as tiny  # noqa: E402

GENERATOR = "tools/reference/gen_llama32_ref.py"
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "llama32_1b")
SUITE = os.path.join(REPO, "fixtures", "small", "llm", "tiny.json")
MODEL_NAME = "llama32_1b"
SOURCE = "meta-llama/Llama-3.2-1B"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
TOP_K = 8
RUNS = (("f64_kvf32", "float64", "f32"), ("f64_kvf16", "float64", "f16"), ("f32_kvf32", "float32", "f32"))
SCHEMA_VERSION = 1


def file_hashes(model_dir: str) -> dict[str, str]:
    out = {}
    for name in FILES:
        h = hashlib.sha256()
        with open(os.path.join(model_dir, name), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[name] = h.hexdigest()
    return out


def load(model_dir: str, dtype: Any) -> Any:
    """transformers' LlamaForCausalLM in `dtype`, eager attention, with f64 RoPE angles."""
    torch, transformers = tiny.torch, tiny.transformers
    model = transformers.LlamaForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype), attn_implementation="eager").eval()
    cfg = model.config
    rope = cfg.rope_parameters
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    model.model.rotary_emb = tiny.F64Rotary(tiny.inv_freq_f64(head_dim, rope["rope_theta"], rope, None))
    return tiny.TorchModel(model, "hf", f"transformers LlamaForCausalLM in {dtype}")


def prompts(model_dir: str) -> list[dict[str, Any]]:
    """The tiny models' prompts, tokenized by the model's tokenizer (with BOS)."""
    with open(SUITE, encoding="utf-8") as fh:
        suite = json.load(fh)
    tok = tiny.transformers.AutoTokenizer.from_pretrained(model_dir)
    out = []
    for p in suite["prompts"]:
        ids = tok(p["text"])["input_ids"]
        if ids[0] != tok.bos_token_id:
            raise SystemExit(f"error: the tokenizer does not start {p['name']!r} with BOS")
        out.append({"name": p["name"], "text": p["text"], "ids": list(ids)})
    return out


def generate(model_dir: str, versions: dict[str, str]) -> dict[str, bytes]:
    np, torch = tiny.np, tiny.torch
    torch.set_num_threads(tiny.THREADS_TORCH)  # the CPU-independent configuration of gen_llm_tiny
    hashes = file_hashes(model_dir)
    plist = prompts(model_dir)
    runs: dict[str, dict[str, tiny.TorchRun]] = {}
    for name, dtype, cache in RUNS:
        tm = load(model_dir, dtype)
        runs[name] = {p["name"]: tiny.torch_greedy(tm, p["ids"], cache == "f16") for p in plist}
        del tm
    ref = runs["f64_kvf32"]
    id_sets = {}
    for p in plist:
        r = ref[p["name"]]
        top = np.argsort(-r.logits, axis=-1, kind="stable")[:, :TOP_K]
        id_sets[p["name"]] = np.array(sorted(set(top.ravel().tolist()) | set(p["ids"]) | set(r.tokens)), dtype=np.int64)
    out = {}
    for name, dtype, cache in RUNS:
        tensors, entries = {}, []
        for p in plist:
            r, ids = runs[name][p["name"]], id_sets[p["name"]]
            rows = r.logits
            m = rows.max(-1, keepdims=True)
            lse = (m[:, 0] + np.log(np.exp(rows - m).sum(-1))).astype(np.float32)
            tensors[f"ids_{p['name']}"] = ids
            tensors[f"logits_{p['name']}"] = rows[:, ids].astype(np.float32)
            tensors[f"lse_{p['name']}"] = lse
            tensors[f"tokens_{p['name']}"] = np.array(r.tokens, dtype=np.int64)
            entries.append({
                "name": p["name"], "text": p["text"], "ids": p["ids"], "token_ids": f"ids_{p['name']}",
                "logits": f"logits_{p['name']}", "lse": f"lse_{p['name']}", "tokens": f"tokens_{p['name']}",
            })
        sidecar = {
            "schema_version": SCHEMA_VERSION,
            "model": MODEL_NAME,
            "case": name,
            "description": f"{SOURCE} (HF weights) in transformers, {dtype} compute, {cache} KV cache: greedy tokens and "
                           "logits at every prompt position and greedy step, at a fixed set of token ids",
            "source": {"repository": SOURCE, "files": hashes},
            "dtype": "f64" if dtype == "float64" else "f32",
            "kv_cache": cache,
            "n_predict": tiny.N_PREDICT,
            "prompts": entries,
            "tensors": tiny.tensor_entries(tensors),
            "reference": f"transformers LlamaForCausalLM.from_pretrained in {dtype}, eager attention, RoPE angles in f64 "
                         "(graph-ir.md 3.4.1, llama3 scaling from config.json), no KV cache (every step recomputes the "
                         "sequence)" + ("; keys after RoPE and values rounded to f16 before attention" if cache == "f16" else ""),
            "notes": "logits_<prompt>[i, j] is the logit of token ids_<prompt>[j] at row i (rows as in gen_llm_tiny.py: "
                     "prompt positions, then the greedy steps); lse_<prompt>[i] is the log-sum-exp of the full row i. "
                     "ids_<prompt> is the same in every run of a prompt: the f64 reference's top-8 of every row, the "
                     "prompt and its greedy tokens. Greedy: argmax, ties to the lowest id; end-of-text is not special",
            "generator": GENERATOR,
            "versions": versions,
        }
        out[name + ".json"] = fixturelib.canonical_json(sidecar).encode()
        out[name + ".safetensors"] = tiny.serialize(tensors)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the downloaded HF directory")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/llama32_1b)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="run with versions other than the pinned ones (never for committed fixtures)")
    args = parser.parse_args(argv)
    if tiny.IMPORT_ERROR is not None:
        print(f"error: {tiny.IMPORT_ERROR}. Install tools/reference/requirements.txt (docs/dev-environment.md).", file=sys.stderr)
        return 2
    mismatch = tiny.version_problems()
    if mismatch and not args.allow_version_mismatch:
        for line in mismatch:
            print(f"error: {line}", file=sys.stderr)
        return 2
    config = ENV_CONFLICTS + tiny.reproducibility_problems()
    if config:
        for line in config:
            print(f"error: {line}", file=sys.stderr)
        return 2
    files = generate(args.model, tiny.installed_versions())
    if not args.check:
        os.makedirs(args.out, exist_ok=True)
        for name in fixturelib.list_files(args.out):
            os.remove(os.path.join(args.out, name))
        for name, data in files.items():
            tiny.write_bytes(os.path.join(args.out, name), data)
        print(f"wrote {len(files)} files to {args.out}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in files.items():
            tiny.write_bytes(os.path.join(tmp, name), data)
        problems = fixturelib.compare_trees(args.out, tmp)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        return 1
    print(f"ok: {len(files)} files match {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
