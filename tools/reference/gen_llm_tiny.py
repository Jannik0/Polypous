#!/usr/bin/env python3
"""Tiny Llama-family test models and their references (docs/testing-strategy.md §3.13).

    python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp            # everything
    python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --check    # regenerate and compare
    python tools/reference/gen_llm_tiny.py --check --torch-only                # no llama.cpp: HF files and
                                                                               # PyTorch references only
    python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --report   # cross-check numbers
    python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --check --stage DIR  # release assets

What it makes, from fixed seeds and pinned versions:
- a byte-level BPE tokenizer (HF `tokenizers`, 512 tokens) trained on Lewis Carroll's "Alice's
  Adventures in Wonderland" (1865, public domain), read from the `nltk-gutenberg` manifest entry;
- three random-weight models in transformers' format (`config.json`, `model.safetensors` in F16,
  the tokenizer): `llama_mha`, `llama_gqa` (grouped queries, tied embeddings, NTK-by-parts RoPE
  scaling, `rope_type: "llama3"`) and `mistral_swa` (sliding window shorter than the prompts plus generation);
- each model as GGUF through the pinned llama.cpp (`convert_hf_to_gguf.py` to F16, `llama-quantize`
  to Q8_0, Q4_K_M, Q5_K_M and Q6_K);
- the PyTorch references: transformers' own modeling code in f64 on the weights of each file
  (dequantized by gguf-py for GGUF), logits at every prompt position and every greedy step;
- the llama.cpp references: first-step logits, greedy tokens and the top-1/top-2 gap per step from
  llama.cpp's CPU backend, through `llamacpp_logits.cpp`.

The model files (HF and GGUF) go to `fixtures/cache/llm-tiny/<model>/` and are hosted on the
release `fixtures-llm-tiny-v1` (their `llm-tiny-*` entries in `fixtures/manifest.json` are
rewritten by this script); the references go to `fixtures/small/llm/` and are committed. `--check`
regenerates both into a temporary directory and compares the references byte for byte and the
model files with the manifest's SHA-256. `--torch-only` skips llama.cpp: the GGUF files are read
from the cache (`fetch_fixtures.py 'llm-tiny-*'`) and the llama.cpp references are not checked.

llama.cpp: a checkout of the reference commit (formats.md §2), built by this script into
`<llama-cpp>/build-polypous` with the CMake flags of `CMAKE_FLAGS` (CPU only, AVX2/FMA, no native
tuning). Needs the pinned Python environment (requirements.txt), CMake and a C++ compiler.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402

# CPU-independent PyTorch numerics (docs/testing-strategy.md §3.3, §3.13). The f64 references round
# to f16 inside the computation (the f16 KV cache) and to f32 (the stored logits; the f32 runs of
# gen_llama32_ref.py), and the last bits of an f64 matmul depend on the kernels PyTorch and MKL pick
# for the CPU (AVX-512 or AVX2 blocking): a flip in such a rounding is carried through the model.
# So the program pins ATen's generic kernels, MKL's conditional numerical reproducibility path and
# the thread counts (fixturelib.TORCH_CPU_ENV) before torch is imported. Only when run as a program:
# an import (the unit tests) must not change other generators' numerics.
THREADS_TORCH = fixturelib.TORCH_THREADS
ENV_CONFLICTS = fixturelib.pin_torch_cpu_environment() if __name__ == "__main__" else []

try:
    import numpy as np
    import safetensors
    import safetensors.numpy
    import tokenizers
    import torch
    import transformers
    from tokenizers import Regex, decoders, models, pre_tokenizers, processors, trainers

    IMPORT_ERROR = None
    _Module = torch.nn.Module
except ImportError as e:  # the stdlib-only parts (constants, schema) stay importable
    IMPORT_ERROR = e
    _Module = object

GENERATOR = "tools/reference/gen_llm_tiny.py"
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "llm")
DEFAULT_CACHE = os.path.join(REPO, "fixtures", "cache")
DEFAULT_MANIFEST = os.path.join(REPO, "fixtures", "manifest.json")
PYTHON = "3.14"
PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "numpy", "gguf")
SCHEMA_VERSION = 1

# --- llama.cpp ------------------------------------------------------------------------------
LLAMA_CPP_COMMIT = "75bfc7de2e3ef91254aae7dac51a382465b66e76"
BUILD_DIR = "build-polypous"
# CPU only. No native tuning, so the results don't depend on the build machine's CPU beyond
# AVX2/FMA (the reference machine's and the cloud's): ggml's CPU kernels differ between ISA levels
# (AVX-512 vs AVX2 block sums), and the references must be reproducible on both.
CMAKE_FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_SSE42=ON",
    "-DGGML_AVX=ON",
    "-DGGML_AVX2=ON",
    "-DGGML_FMA=ON",
    "-DGGML_F16C=ON",
    "-DGGML_BMI2=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX_VNNI=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_VULKAN=OFF",
    "-DGGML_METAL=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
)
CMAKE_TARGETS = ("llama-quantize", "llama")
LOGITS_PROGRAM = "llamacpp_logits"
LOGITS_SOURCE = os.path.join(HERE, "llamacpp_logits.cpp")
LIBS = ("src/libllama.a", "ggml/src/libggml.a", "ggml/src/libggml-cpu.a", "ggml/src/libggml-base.a")
THREADS = 4
QUANT_THREADS = 4

# --- Tokenizer ------------------------------------------------------------------------------
TEXT_ENTRY = "nltk-gutenberg"
TEXT_MEMBER = "gutenberg/carroll-alice.txt"
TEXT_SHA256 = "5ce9042c0d8536b072b61d4c7c4e6d70c72d9dbb5f3d816261326d9280749266"
TEXT_SIZE = 144395
VOCAB_SIZE = 512
BOS = "<|begin_of_text|>"
EOS = "<|end_of_text|>"
# Llama 3's pre-tokenizer (its tokenizer.json): this regex, then byte-level mapping. llama.cpp's
# `llama-bpe` pre-tokenizer implements exactly this split, so the converter is told to write
# `tokenizer.ggml.pre = "llama-bpe"` (see `convert_bootstrap`).
PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
GGUF_PRE = "llama-bpe"
MODEL_MAX_LENGTH = 512

# --- Prompts and generation -----------------------------------------------------------------
N_PREDICT = 32


@dataclasses.dataclass(frozen=True)
class Prompt:
    name: str
    text: str


# Fixed before any Polypous result exists (owner decision D4; for the owner to confirm). Text in
# the style of the training text (`long` is a line of the book, the others are ours, MIT);
# `medium` has a digit and non-ASCII characters (the curly quotes are byte tokens: the training
# text is ASCII). 14, 31 and 40 tokens with BOS; `medium` and `long` are longer than
# `mistral_swa`'s window. `medium` is the one of six wordings tried whose llama.cpp F16 gaps all
# pass LLAMACPP_RULES on every model (D4's prompt selection; the others are unchanged).
PROMPTS = (
    Prompt("short", "Alice was beginning to get very tired"),
    Prompt("medium", "At 3 o'clock the Queen shouted: \u201cOff with her head!\u201d"),
    Prompt("long", "'I could tell you my adventures--beginning from this morning,' said Alice a little timidly."),
)

# --- Models ---------------------------------------------------------------------------------
HIDDEN = 256  # a multiple of 256, the k-quant super-block: every matrix row is whole super-blocks
INTERMEDIATE = 512
# Initial values: a standard normal per tensor from its own PCG64 stream, scaled. Large enough that
# the random models are not degenerate (attention is not uniform, layers matter next to the
# embedding, greedy output is not one repeated token) and the logits are decisive (the gap rule).
EMBED_STD = 0.3
# std = gain / sqrt(fan_in), by the projection's name.
GAINS = {"q_proj": 0.7, "k_proj": 0.7, "v_proj": 1.5, "o_proj": 1.5, "gate_proj": 2.0, "up_proj": 2.0, "down_proj": 2.0, "lm_head": 6.0}
NORM_RANGE = (0.5, 1.5)  # RMSNorm weights uniform in this range, so a test that ignores them fails


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    arch: str  # transformers class
    description: str
    seed: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope: dict[str, Any]
    tied: bool
    sliding_window: int | None = None


MODELS = (
    ModelSpec(
        "llama_mha", "LlamaForCausalLM",
        "Llama, multi-head attention (4 query and 4 key/value heads of 64), RoPE theta 10000 without "
        "scaling, separate lm_head",
        seed=1001, layers=2, heads=4, kv_heads=4, head_dim=64, rms_norm_eps=1e-6,
        rope={"rope_type": "default", "rope_theta": 10000.0}, tied=False,
    ),
    ModelSpec(
        "llama_gqa", "LlamaForCausalLM",
        "Llama 3.2-style: grouped-query attention (4 query heads, 2 key/value heads of 64), tied "
        "embeddings, RoPE theta 500000 with ntk_by_parts scaling (factor 8, original_max_position 64, so all "
        "three frequency bands are non-empty and the prompts pass position 64), 3 layers",
        seed=1002, layers=3, heads=4, kv_heads=2, head_dim=64, rms_norm_eps=1e-5,
        rope={
            "rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 64,
        },
        tied=True,
    ),
    ModelSpec(
        "mistral_swa", "MistralForCausalLM",
        "Mistral: grouped-query attention (8 query heads, 2 key/value heads of 32), sliding window 16 "
        "(shorter than the long prompt and than every prompt plus its generation), RoPE theta 10000",
        seed=1003, layers=2, heads=8, kv_heads=2, head_dim=32, rms_norm_eps=1e-5,
        rope={"rope_type": "default", "rope_theta": 10000.0}, tied=False, sliding_window=16,
    ),
)

# GGUF formats: (name, llama-quantize type or None for the converter's F16).
GGUF_FORMATS = (("f16", None), ("q8_0", "Q8_0"), ("q4_k_m", "Q4_K_M"), ("q5_k_m", "Q5_K_M"), ("q6_k", "Q6_K"))
HF_FORMAT = "hf"

# --- Release --------------------------------------------------------------------------------
RELEASE = "fixtures-llm-tiny-v1"
RELEASE_URL = f"https://github.com/Jannik0/Polypous/releases/download/{RELEASE}/"
CACHE_DIR = "llm-tiny"
HF_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
LICENSE = (
    "MIT: random-weight test model generated by tools/reference/gen_llm_tiny.py (tokenizer trained by it on "
    "Lewis Carroll's Alice's Adventures in Wonderland, public domain; GGUF files by llama.cpp at commit 75bfc7d, "
    "MIT). docs/testing-strategy.md 3.13"
)

# --- Comparison rules written into the sidecars (docs/testing-strategy.md §3.13; for the owner to
# confirm) ----------------------------------------------------------------------------------
# PyTorch: a Polypous run with compute dtype f32 against the f64 reference of the same file and KV
# cache dtype, every logit of every row: |actual - expected| <= atol + rtol * |expected|. Measured
# (--report): PyTorch f32 with the f64 RoPE table misses the f64 reference by at most 4.3e-5 with an
# f32 cache (0.15 of this tolerance) and 3.7e-3 with an f16 cache (0.19): f32 rounds some keys and
# values to the other f16 neighbour than f64 does.
TORCH_TOLERANCES = {
    "f32": {"exact": False, "atol": 3e-4, "rtol": 1e-4},
    "f16": {"exact": False, "atol": 2e-2, "rtol": 1e-3},
}
# Which PyTorch references are stored: the f32 cache for every format (the strict check of each
# file), the f16 cache (Polypous's default) for the HF path and for Q4_K_M.
TORCH_CASES = [(HF_FORMAT, "f32"), (HF_FORMAT, "f16")] + [(f, "f32") for f, _ in GGUF_FORMATS] + [("q4_k_m", "f16")]
# llama.cpp: testing-strategy.md §2's LLM end-to-end row with D4's gap rule, per format family.
# Greedy tokens are compared up to the first step whose llama.cpp top-1/top-2 gap is below
# `gap_threshold` (`robust_tokens`); the top-5 overlap only when the first step's 5th/6th margin
# is at least `gap_threshold`. F16: llama.cpp keeps the activations in f32 and misses the f64
# reference by at most 1.1e-3 (measured), so a flip needs a gap below 2.2e-3; 0.02 leaves 9x, and
# every prompt passes all 32 steps on every model (the generator asserts it). Q8_0 and k-quants:
# llama.cpp quantizes the activations to 8 bits (Q8_0, Q8_K), which these random models amplify to
# logit differences of up to 1.1 (4.5% of the largest logit, measured), so their tokens can flip
# wherever the gap is below 2.2: 4.0 leaves 1.8x, and few tokens are compared. Cosine: §2's 0.999
# for F16 (measured 1 - cos < 1e-7); 0.995 for the quantized formats (measured worst 0.99832).
LLAMACPP_RULES = {
    "f16": {"gap_threshold": 0.02, "cosine_min": 0.999, "top_k": 5},
    "quant": {"gap_threshold": 4.0, "cosine_min": 0.995, "top_k": 5},
}
MIN_DISTINCT_TOKENS = 10  # the generator refuses a model whose greedy output is more repetitive


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seed_of(*parts: Any) -> int:
    """A 64-bit seed derived from a path of names (the first 8 bytes of its SHA-256)."""
    return int.from_bytes(hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()[:8], "little")


# =============================================================================================
# Versions


def installed_versions() -> dict[str, str]:
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
        "gguf": importlib.metadata.version("gguf"),
    }


def pinned_versions() -> dict[str, str]:
    pins = {}
    with open(REQUIREMENTS, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if "==" in line and not line.startswith("#"):
                name, version = line.split("==", 1)
                pins[name.strip().lower()] = version.split()[0]
    return pins


def reproducibility_problems() -> list[str]:
    """Why this process can't compute CPU-independent references: conflicting environment
    variables, torch imported before this module, or another ATen kernel set or thread count."""
    problems = list(ENV_CONFLICTS)
    for k, v in fixturelib.TORCH_CPU_ENV.items():
        if os.environ.get(k) != v:
            problems.append(f"{k} is {os.environ.get(k)!r}, the references need {v!r}")
    capability = torch.backends.cpu.get_cpu_capability()
    if capability != "DEFAULT":
        problems.append(f"ATen uses its {capability} kernels, the references need DEFAULT (ATEN_CPU_CAPABILITY=default)")
    if torch.get_num_threads() != THREADS_TORCH:
        problems.append(f"torch runs {torch.get_num_threads()} threads, the references need {THREADS_TORCH}")
    return problems


def torch_config() -> dict[str, Any]:
    """What tiny.json records of the PyTorch configuration (the same on every machine)."""
    return {"env": dict(fixturelib.TORCH_CPU_ENV), "threads": THREADS_TORCH, "aten_cpu_capability": "DEFAULT"}


def version_problems() -> list[str]:
    have = installed_versions()
    pins = pinned_versions()
    problems = [] if have["python"] == PYTHON else [f"Python {have['python']} is running, the fixtures use {PYTHON}"]
    return problems + [f"{p} {have[p]} is installed, requirements.txt pins {pins.get(p)}" for p in PACKAGES if pins.get(p) != have[p]]


# =============================================================================================
# Tokenizer


def training_text(cache: str) -> str:
    """Alice's Adventures in Wonderland from the `nltk-gutenberg` manifest entry (hash-checked)."""
    entry = manifest_entry(DEFAULT_MANIFEST, TEXT_ENTRY)
    path = os.path.join(cache, entry["path"])
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path} is missing; run python tools/reference/fetch_fixtures.py {TEXT_ENTRY}")
    with open(path, "rb") as fh:
        archive = fh.read()
    if sha256_hex(archive) != entry["sha256"]:
        raise SystemExit(f"error: {path} does not match its manifest SHA-256")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        info = z.getinfo(TEXT_MEMBER)
        if info.file_size != TEXT_SIZE:
            raise SystemExit(f"error: {TEXT_MEMBER} has {info.file_size} bytes, expected {TEXT_SIZE}")
        data = z.read(info)
    if sha256_hex(data) != TEXT_SHA256:
        raise SystemExit(f"error: {TEXT_MEMBER} does not match its SHA-256")
    return data.decode("ascii")


def pre_tokenizer_json() -> dict[str, Any]:
    """The pre-tokenizer as tokenizer.json stores it (the converter bootstrap compares with it)."""
    tok = tokenizers.Tokenizer(models.BPE())
    tok.pre_tokenizer = make_pre_tokenizer()
    return json.loads(tok.to_str())["pre_tokenizer"]


def make_pre_tokenizer() -> Any:
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZER_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
    ])


def train_tokenizer(text: str) -> dict[str, bytes]:
    """tokenizer.json and tokenizer_config.json. BPE training in `tokenizers` is deterministic for a
    given input (merges are ranked by count, ties by the pair), which `--check` confirms."""
    tok = tokenizers.Tokenizer(models.BPE(byte_fallback=False, ignore_merges=True))
    tok.pre_tokenizer = make_pre_tokenizer()
    tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, min_frequency=2, show_progress=False, special_tokens=[BOS, EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator([text], trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single=f"{BOS} $A", pair=f"{BOS} $A {BOS} $B", special_tokens=[(BOS, tok.token_to_id(BOS))]
    )
    if tok.get_vocab_size() != VOCAB_SIZE or tok.token_to_id(BOS) != 0 or tok.token_to_id(EOS) != 1:
        raise SystemExit("error: the trained tokenizer does not have the expected size and special ids")
    config = {
        "add_bos_token": True,
        "add_eos_token": False,
        "bos_token": BOS,
        "clean_up_tokenization_spaces": False,
        "eos_token": EOS,
        "model_max_length": MODEL_MAX_LENGTH,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    return {
        "tokenizer.json": (tok.to_str(pretty=True) + "\n").encode("utf-8"),
        "tokenizer_config.json": fixturelib.canonical_json(config).encode("utf-8"),
    }


def encode_prompts(tok_files: dict[str, bytes]) -> dict[str, list[int]]:
    tok = tokenizers.Tokenizer.from_str(tok_files["tokenizer.json"].decode("utf-8"))
    ids = {}
    for p in PROMPTS:
        enc = tok.encode(p.text)
        if enc.ids[0] != 0 or tok.decode(enc.ids, skip_special_tokens=True) != p.text:
            raise SystemExit(f"error: prompt {p.name!r} does not round-trip through the tokenizer")
        ids[p.name] = list(enc.ids)
    return ids


# =============================================================================================
# Models (transformers format)


def hf_config(spec: ModelSpec) -> Any:
    common = dict(
        vocab_size=VOCAB_SIZE, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, num_hidden_layers=spec.layers,
        num_attention_heads=spec.heads, num_key_value_heads=spec.kv_heads, head_dim=spec.head_dim,
        max_position_embeddings=MODEL_MAX_LENGTH, rms_norm_eps=spec.rms_norm_eps, rope_parameters=dict(spec.rope),
        tie_word_embeddings=spec.tied, bos_token_id=0, eos_token_id=1, initializer_range=0.02,
        architectures=[spec.arch], dtype="float16",
    )
    if spec.arch == "MistralForCausalLM":
        return transformers.MistralConfig(**common, sliding_window=spec.sliding_window)
    if spec.sliding_window is not None:
        raise ValueError("sliding windows are only set for Mistral")
    return transformers.LlamaConfig(**common, mlp_bias=False, attention_bias=False)


def model_class(arch: str) -> Any:
    return {"LlamaForCausalLM": transformers.LlamaForCausalLM, "MistralForCausalLM": transformers.MistralForCausalLM}[arch]


def init_weights(spec: ModelSpec) -> dict[str, np.ndarray]:
    """F16 weights of the model, in transformers' state_dict names and layout. Each tensor comes from
    its own PCG64 stream (seed from the model's seed and the tensor name), so they don't depend on
    each other or on PyTorch's generator. Values below the smallest normal f16 (2^-14) become 0:
    subnormal weights would be backend-defined in f16 compute (testing-strategy.md §3.5)."""
    config = hf_config(spec)
    with torch.device("meta"):
        shapes = {k: tuple(v.shape) for k, v in model_class(spec.arch)(config).state_dict().items()}
    if spec.tied:
        shapes.pop("lm_head.weight")
    weights = {}
    for name in sorted(shapes):
        shape = shapes[name]
        rng = np.random.Generator(np.random.PCG64(seed_of(spec.name, spec.seed, name)))
        if name.endswith("norm.weight"):
            values = rng.uniform(*NORM_RANGE, size=shape)
        elif name == "model.embed_tokens.weight":
            values = rng.standard_normal(shape) * EMBED_STD
        else:
            gain = GAINS[name.split(".")[-2]]
            values = rng.standard_normal(shape) * (gain / math.sqrt(shape[1]))
        half = values.astype(np.float16)
        half[np.abs(half) < np.float16(2.0**-14)] = 0
        weights[name] = half
    return weights


def hf_files(spec: ModelSpec, tok_files: dict[str, bytes]) -> dict[str, bytes]:
    config = hf_config(spec)
    weights = init_weights(spec)
    files = dict(tok_files)
    files["config.json"] = (config.to_json_string(use_diff=False)).encode("utf-8")
    files["model.safetensors"] = safetensors.numpy.save(weights, metadata={"format": "pt"})
    return files


# =============================================================================================
# llama.cpp: build, convert, quantize, run


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise SystemExit(f"error: {' '.join(cmd[:3])} ... exited with {proc.returncode}")
    return proc


def llama_cpp_commit(llama: str) -> str:
    return run(["git", "-C", llama, "rev-parse", "HEAD"]).stdout.strip()


def build_llama_cpp(llama: str) -> dict[str, Any]:
    """Builds llama.cpp (CPU only) and the logits program; returns what the sidecars record."""
    commit = llama_cpp_commit(llama)
    if commit != LLAMA_CPP_COMMIT:
        raise SystemExit(f"error: {llama} is at {commit}, the reference commit is {LLAMA_CPP_COMMIT}")
    build = os.path.join(llama, BUILD_DIR)
    run(["cmake", "-S", llama, "-B", build, *CMAKE_FLAGS])
    run(["cmake", "--build", build, "-j", str(os.cpu_count() or 2), "--target", *CMAKE_TARGETS])
    cxx = os.environ.get("CXX", "g++")
    compile_cmd = [
        cxx, "-O2", "-std=c++17", "-I", os.path.join(llama, "include"), "-I", os.path.join(llama, "ggml", "include"),
        LOGITS_SOURCE, "-o", os.path.join(build, LOGITS_PROGRAM),
        *[os.path.join(build, lib) for lib in LIBS], "-fopenmp", "-lpthread", "-ldl",
    ]
    run(compile_cmd)
    # The compiler is printed, not recorded: its version string differs between machines and
    # changes no output (the reference machine's gcc 14 and the cloud's gcc 13 give the same bytes).
    print(f"llama.cpp {commit[:7]} built with {run([cxx, '--version']).stdout.splitlines()[0]}", file=sys.stderr)
    return {
        "commit": commit,
        "cmake_flags": list(CMAKE_FLAGS),
        "logits_program": "tools/reference/llamacpp_logits.cpp, compiled with "
                          "`c++ -O2 -std=c++17` against the static libraries "
                          + ", ".join(LIBS) + " (`-fopenmp -lpthread -ldl`)",
    }


def convert_bootstrap() -> str:
    """Python run as `python -c` around llama.cpp's converter. The converter identifies a BPE
    pre-tokenizer by hashing the token ids of a test string, so a tokenizer it has never seen
    (ours) is refused (`get_vocab_base_pre` raises NotImplementedError). This wraps that method:
    when the converter doesn't recognise the tokenizer and its pre-tokenizer is exactly Llama 3's
    (compared as JSON), it answers `llama-bpe`, llama.cpp's implementation of that pre-tokenizer;
    otherwise the converter's error stands. Nothing else of the converter changes."""
    return (
        "import json, runpy, sys\n"
        "llama, model_dir, expected = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])\n"
        "sys.path[:0] = [llama, llama + '/gguf-py']\n"
        "from conversion import base\n"
        "original = base.TextModel.get_vocab_base_pre\n"
        "def get_vocab_base_pre(self, tokenizer):\n"
        "    try:\n"
        "        return original(self, tokenizer)\n"
        "    except NotImplementedError:\n"
        "        with open(model_dir + '/tokenizer.json', encoding='utf-8') as fh:\n"
        "            if json.load(fh)['pre_tokenizer'] != expected:\n"
        "                raise\n"
        f"        return {GGUF_PRE!r}\n"
        "base.TextModel.get_vocab_base_pre = get_vocab_base_pre\n"
        "sys.argv = [llama + '/convert_hf_to_gguf.py'] + sys.argv[4:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )


def convert_command(llama: str, model_dir: str, outfile: str) -> list[str]:
    return [
        sys.executable, "-c", convert_bootstrap(), llama, model_dir, json.dumps(pre_tokenizer_json()),
        model_dir, "--outfile", outfile, "--outtype", "f16",
    ]


def quantize_command(llama: str, src: str, dst: str, qtype: str) -> list[str]:
    return [os.path.join(llama, BUILD_DIR, "bin", "llama-quantize"), src, dst, qtype, str(QUANT_THREADS)]


def make_gguf(llama: str, spec: ModelSpec, files: dict[str, bytes], work: str) -> dict[str, bytes]:
    """The model's GGUF files by format name."""
    model_dir = os.path.join(work, spec.name)
    os.makedirs(model_dir)
    for name, data in files.items():
        with open(os.path.join(model_dir, name), "wb") as fh:
            fh.write(data)
    out = {}
    f16 = os.path.join(work, f"{spec.name}-f16.gguf")
    run(convert_command(llama, model_dir, f16))
    for fmt, qtype in GGUF_FORMATS:
        path = os.path.join(work, f"{spec.name}-{fmt}.gguf")
        if qtype is not None:
            run(quantize_command(llama, f16, path, qtype))
        with open(path, "rb") as fh:
            out[fmt] = fh.read()
    return out


@dataclasses.dataclass
class LlamaCppRun:
    tokenized: list[int]
    prompt_logits: np.ndarray  # [n_prompt, vocab]
    tokens: list[int]
    step_logits: np.ndarray  # [N_PREDICT, vocab]


def run_llama_cpp(llama: str, gguf_path: str, prompt_ids: dict[str, list[int]], work: str, threads: int = THREADS) -> dict[str, LlamaCppRun]:
    prompts_txt = os.path.join(work, "prompts.txt")
    with open(prompts_txt, "w", encoding="ascii", newline="\n") as fh:
        for p in PROMPTS:
            fh.write(p.text.encode("utf-8").hex() + " " + " ".join(map(str, prompt_ids[p.name])) + "\n")
    out_bin = os.path.join(work, "logits.bin")
    run([os.path.join(llama, BUILD_DIR, LOGITS_PROGRAM), gguf_path, str(threads), str(N_PREDICT), prompts_txt, out_bin])
    with open(out_bin, "rb") as fh:
        data = fh.read()
    pos, runs = 0, {}

    def take(fmt: str, count: int) -> tuple:
        nonlocal pos
        size = struct.calcsize(f"<{count}{fmt}")
        values = struct.unpack_from(f"<{count}{fmt}", data, pos)
        pos += size
        return values

    for p in PROMPTS:
        n_prompt, n_vocab, n_tok = take("i", 3)
        tokenized = list(take("i", n_tok))
        prompt_logits = np.array(take("f", n_prompt * n_vocab), dtype=np.float32).reshape(n_prompt, n_vocab)
        tokens = list(take("i", N_PREDICT))
        step_logits = np.array(take("f", N_PREDICT * n_vocab), dtype=np.float32).reshape(N_PREDICT, n_vocab)
        runs[p.name] = LlamaCppRun(tokenized, prompt_logits, tokens, step_logits)
    if pos != len(data):
        raise SystemExit(f"error: {out_bin} has {len(data) - pos} trailing bytes")
    return runs


# =============================================================================================
# PyTorch references


class F64Rotary(_Module):
    """transformers' rotary embedding with the angles in f64: `inv_freq` as graph-ir.md §3.4.1
    computes it (in f64), and `cos`/`sin` of `position · inv_freq` in f64. transformers' own module
    computes the angles in f32 whatever the model's dtype, which an f64 reference must not."""

    def __init__(self, inv_freq: torch.Tensor):
        super().__init__()
        self.inv_freq = inv_freq.to(torch.float64)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.to(torch.float64)[..., None] * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def inv_freq_f64(head_dim: int, theta: float, rope: dict[str, Any] | None, freq_factors: np.ndarray | None) -> torch.Tensor:
    """graph-ir.md §3.4.1 steps 1 and 2, in f64."""
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    if freq_factors is not None:
        inv = inv / torch.from_numpy(freq_factors.astype(np.float32)).to(torch.float64)
    kind = (rope or {}).get("rope_type", "default")
    if kind == "llama3":
        factor, low, high = rope["factor"], rope["low_freq_factor"], rope["high_freq_factor"]
        orig = rope["original_max_position_embeddings"]
        wl = 2 * math.pi / inv
        s = (orig / wl - low) / (high - low)
        inv = torch.where(wl < orig / high, inv, torch.where(wl > orig / low, inv / factor, (1 - s) * inv / factor + s * inv))
    elif kind != "default":
        raise ValueError(f"rope type {kind!r}")
    return inv


class F16Cache:
    """Context manager: transformers' eager attention with the keys (after RoPE) and values rounded
    to f16 first, as an f16 KV cache stores them (graph-ir.md §3.4.2, step 1: the new tokens' own
    keys and values are read back from the cache too)."""

    MODULES = ("llama", "mistral")

    def __enter__(self) -> "F16Cache":
        self.saved = []
        for name in self.MODULES:
            module = __import__(f"transformers.models.{name}.modeling_{name}", fromlist=["eager_attention_forward"])
            original = module.eager_attention_forward

            def rounded(mod, query, key, value, *args, _original=original, **kwargs):
                key = key.to(torch.float16).to(key.dtype)
                value = value.to(torch.float16).to(value.dtype)
                return _original(mod, query, key, value, *args, **kwargs)

            self.saved.append((module, original))
            module.eager_attention_forward = rounded
        return self

    def __exit__(self, *exc: Any) -> None:
        for module, original in self.saved:
            module.eager_attention_forward = original


@dataclasses.dataclass
class TorchModel:
    model: Any
    source: str  # "hf" or "gguf"
    notes: str


def unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Inverse of llama.cpp's `LlamaModel.permute` (rows of the q/k projections, convert_hf_to_gguf):
    llama.cpp stores Llama's q and k rows reordered for its interleaved RoPE; transformers' layout
    is the halves (`rotate_half`) one (graph-ir.md §3.4.1, `style`). A permutation of rows: exact."""
    rows = w.shape[0]
    return w.reshape(n_head, rows // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def torch_from_hf(spec: ModelSpec, model_dir: str, dtype: Any = None) -> TorchModel:
    dtype = dtype or torch.float64
    model = model_class(spec.arch).from_pretrained(model_dir, dtype=dtype, attn_implementation="eager").eval()
    cfg = model.config
    model.model.rotary_emb = F64Rotary(inv_freq_f64(cfg.head_dim, cfg.rope_parameters["rope_theta"], cfg.rope_parameters, None))
    return TorchModel(model, "hf", f"transformers {spec.arch} from the HF files (config.json, model.safetensors)")


GGUF_NAMES = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
GGUF_LAYER_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}


def gguf_field(reader: Any, key: str) -> Any:
    field = reader.fields[key]
    return field.contents()


def gguf_tensor_types(path: str) -> dict[str, str]:
    import gguf

    reader = gguf.GGUFReader(path)
    return {t.name: t.tensor_type.name for t in reader.tensors}


def torch_from_gguf(path: str, dtype: Any = None) -> TorchModel:
    """transformers' LlamaForCausalLM built from what the GGUF file says: its metadata (dims, eps,
    RoPE base) and its tensors, dequantized by gguf-py (the bit-exact reference of quantization.md
    §2), with the q/k rows unpermuted. `rope_freqs.weight` (`rope_type: "llama3"` scaling as llama.cpp stores it)
    divides the frequencies as graph-ir.md §3.4.1's `freq_factors` does; no `output.weight` means
    tied embeddings. The file has no sliding window (llama.cpp converts Mistral to `llama`)."""
    import gguf

    dtype = dtype or torch.float64
    reader = gguf.GGUFReader(path)
    arch = gguf_field(reader, "general.architecture")
    if arch != "llama":
        raise SystemExit(f"error: {path}: architecture {arch!r}, expected 'llama'")
    meta = {k: gguf_field(reader, f"llama.{k}") for k in (
        "block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.dimension_count", "context_length", "vocab_size",
        "attention.key_length", "attention.value_length")}
    tensors = {}
    for t in reader.tensors:
        values = gguf.quants.dequantize(t.data, t.tensor_type)
        shape = tuple(int(n) for n in reversed(t.shape.tolist()))
        tensors[t.name] = np.asarray(values, dtype=np.float32).reshape(shape)
    n_head, n_kv = int(meta["attention.head_count"]), int(meta["attention.head_count_kv"])
    hidden = int(meta["embedding_length"])
    head_dim = int(meta["attention.key_length"])
    if int(meta["attention.value_length"]) != head_dim or int(meta["rope.dimension_count"]) != head_dim:
        raise SystemExit(f"error: {path}: key/value lengths and RoPE dims differ (not a model of this suite)")
    tied = "output.weight" not in tensors
    freq_factors = tensors.pop("rope_freqs.weight", None)
    config = transformers.LlamaConfig(
        vocab_size=int(meta["vocab_size"]), hidden_size=hidden, intermediate_size=int(meta["feed_forward_length"]),
        num_hidden_layers=int(meta["block_count"]), num_attention_heads=n_head, num_key_value_heads=n_kv,
        head_dim=head_dim, max_position_embeddings=int(meta["context_length"]),
        rms_norm_eps=float(meta["attention.layer_norm_rms_epsilon"]),
        rope_parameters={"rope_type": "default", "rope_theta": float(meta["rope.freq_base"])},
        tie_word_embeddings=tied, attn_implementation="eager",
    )
    state = {}
    for name, value in tensors.items():
        if name in GGUF_NAMES:
            state[GGUF_NAMES[name]] = value
            continue
        parts = name.split(".", 2)
        if parts[0] != "blk" or parts[2] not in GGUF_LAYER_NAMES:
            raise SystemExit(f"error: {path}: unexpected tensor {name!r}")
        if parts[2] == "attn_q.weight":
            value = unpermute(value, n_head)
        elif parts[2] == "attn_k.weight":
            value = unpermute(value, n_kv)
        state[f"model.layers.{parts[1]}.{GGUF_LAYER_NAMES[parts[2]]}"] = value
    model = transformers.LlamaForCausalLM(config).to(dtype).eval()
    sd = {k: torch.from_numpy(np.array(v)).to(dtype) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = {"lm_head.weight"} if tied else set()
    if set(missing) - allowed_missing or unexpected:
        raise SystemExit(f"error: {path}: missing {missing}, unexpected {unexpected}")
    if tied:
        model.tie_weights()
        if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
            raise SystemExit(f"error: {path}: lm_head is not tied to the embedding")
    model.model.rotary_emb = F64Rotary(inv_freq_f64(head_dim, float(meta["rope.freq_base"]), None, freq_factors))
    notes = "transformers LlamaForCausalLM built from the GGUF metadata and its tensors dequantized by gguf-py"
    if freq_factors is not None:
        notes += "; rope_freqs.weight divides the RoPE frequencies (graph-ir.md 3.4.1, freq_factors)"
    return TorchModel(model, "gguf", notes)


@dataclasses.dataclass
class TorchRun:
    logits: np.ndarray  # [n_prompt + N_PREDICT - 1, vocab], f64
    tokens: list[int]


def torch_greedy(tm: TorchModel, ids: list[int], f16_cache: bool) -> TorchRun:
    """Greedy decoding without a KV cache: every step recomputes the whole sequence, so the logits
    of a position depend only on the tokens up to it (causal), as with a cache. The stored logits
    come from the last full pass over prompt + generated tokens."""
    seq = list(ids)
    ctx = F16Cache() if f16_cache else _Null()
    with torch.no_grad(), ctx:
        for _ in range(N_PREDICT - 1):
            out = tm.model(torch.tensor([seq])).logits[0, -1]
            seq.append(int(torch.argmax(out)))
        logits = tm.model(torch.tensor([seq])).logits[0].to(torch.float64).numpy()
    tokens = [int(i) for i in np.argmax(logits[len(ids) - 1:], axis=-1)]
    if tokens[:-1] != seq[len(ids):]:
        raise SystemExit("error: the final pass picks other greedy tokens than the step-by-step passes")
    return TorchRun(logits, tokens)


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


def top2_gap(row: np.ndarray) -> float:
    top = np.sort(row.astype(np.float64))[-2:]
    return float(top[1] - top[0])


def top_k_margin(row: np.ndarray, k: int) -> float:
    """The gap between the k-th and (k+1)-th largest logits (top-k membership is decided by it)."""
    s = np.sort(row.astype(np.float64))[::-1]
    return float(s[k - 1] - s[k])


# =============================================================================================
# Writing the fixtures


def tensor_entries(tensors: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    names = {np.dtype(np.float32): "f32", np.dtype(np.int64): "i64"}
    return [{"name": n, "dtype": names[t.dtype], "shape": list(t.shape)} for n, t in tensors.items()]


def serialize(tensors: dict[str, np.ndarray]) -> bytes:
    return safetensors.numpy.save({k: np.ascontiguousarray(v) for k, v in tensors.items()})


def write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


def write_json(path: str, obj: Any) -> None:
    write_bytes(path, fixturelib.canonical_json(obj).encode("utf-8"))


def hosted_name(model: str, file: str) -> str:
    """The file's name on the release (flat): GGUF files are already `<model>-<format>.gguf`, the HF
    files get the model as a prefix."""
    return file if file.startswith(f"{model}-") else f"{model}-{file}"


def manifest_name(model: str, file: str) -> str:
    return f"llm-tiny-{hosted_name(model, file)}"


def hosted_path(model: str, file: str) -> str:
    """Path inside fixtures/cache/ (the manifest's `path`)."""
    return f"{CACHE_DIR}/{model}/{file}"


def gguf_file(model: str, fmt: str) -> str:
    return f"{model}-{fmt}.gguf"


def manifest_entry(manifest: str, name: str) -> dict[str, Any]:
    with open(manifest, encoding="utf-8") as fh:
        for e in json.load(fh)["entries"]:
            if e["name"] == name:
                return e
    raise SystemExit(f"error: {manifest} has no entry {name!r}")


def manifest_entries(hosted: dict[str, bytes]) -> list[dict[str, Any]]:
    """The `llm-tiny-*` entries for the hosted files (path -> bytes), in path order."""
    out = []
    for path in sorted(hosted):
        model, file = path.split("/")[1:]
        out.append({
            "name": manifest_name(model, file),
            "url": RELEASE_URL + hosted_name(model, file),
            "sha256": sha256_hex(hosted[path]),
            "size": len(hosted[path]),
            "license": LICENSE,
            "path": path,
        })
    return out


def update_manifest(manifest: str, entries: list[dict[str, Any]]) -> None:
    with open(manifest, encoding="utf-8") as fh:
        data = json.load(fh)
    kept = [e for e in data["entries"] if not e["name"].startswith("llm-tiny-")]
    data["entries"] = kept + entries
    write_bytes(manifest, (json.dumps(data, indent=2, ensure_ascii=True) + "\n").encode("utf-8"))


def manifest_problems(manifest: str, entries: list[dict[str, Any]]) -> list[str]:
    with open(manifest, encoding="utf-8") as fh:
        have = {e["name"]: e for e in json.load(fh)["entries"] if e["name"].startswith("llm-tiny-")}
    want = {e["name"]: e for e in entries}
    problems = [f"manifest: {n} is missing" for n in sorted(set(want) - set(have))]
    problems += [f"manifest: {n} is not generated any more" for n in sorted(set(have) - set(want))]
    problems += [f"manifest: {n} differs (sha256/size/url/license/path)" for n in sorted(set(want) & set(have)) if have[n] != want[n]]
    return problems


def suite_sidecar(tok_files: dict[str, bytes], prompt_ids: dict[str, list[int]], build: dict[str, Any] | None, versions: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "description": "The tiny Llama-family test models: tokenizer, fixed prompts, generation and comparison rules, "
                       "llama.cpp build (docs/testing-strategy.md 3.13)",
        "models": [m.name for m in MODELS],
        "formats": [HF_FORMAT] + [f for f, _ in GGUF_FORMATS],
        "tokenizer": {
            "files": {name: sha256_hex(data) for name, data in sorted(tok_files.items())},
            "vocab_size": VOCAB_SIZE,
            "bos": BOS,
            "eos": EOS,
            "add_bos": True,
            "training_text": f"{TEXT_MEMBER} of the manifest entry {TEXT_ENTRY} (sha256 {TEXT_SHA256}): Lewis Carroll, "
                             "Alice's Adventures in Wonderland (1865), public domain",
            "gguf_pre": GGUF_PRE,
        },
        "prompts": [{"name": p.name, "text": p.text, "ids": prompt_ids[p.name]} for p in PROMPTS],
        "n_predict": N_PREDICT,
        "torch_tolerances": TORCH_TOLERANCES,
        "llamacpp_rules": LLAMACPP_RULES,
        "llama_cpp": build,
        "torch_config": torch_config(),
        "generator": GENERATOR,
        "versions": versions,
    }


# =============================================================================================
# Generation


@dataclasses.dataclass
class Output:
    hosted: dict[str, bytes]  # path in fixtures/cache -> bytes
    small: dict[str, bytes]  # path in fixtures/small/llm -> bytes
    report: list[str]


def generate(cache: str, llama: str | None, torch_only: bool, measure: bool) -> Output:
    versions = installed_versions()
    torch.manual_seed(0)
    torch.set_num_threads(THREADS_TORCH)
    text = training_text(cache)
    tok_files = train_tokenizer(text)
    prompt_ids = encode_prompts(tok_files)
    # --torch-only: the llama.cpp build record comes from the committed suite sidecar.
    build = committed_build(DEFAULT_OUT) if torch_only else build_llama_cpp(llama)
    hosted: dict[str, bytes] = {}
    small: dict[str, bytes] = {}
    report: list[str] = []
    with tempfile.TemporaryDirectory() as work:
        for spec in MODELS:
            files = hf_files(spec, tok_files)
            for name in HF_FILES:
                hosted[hosted_path(spec.name, name)] = files[name]
            gguf_dir = os.path.join(work, "gguf-" + spec.name)
            os.makedirs(gguf_dir)
            if torch_only:
                ggufs = {fmt: cached_gguf(cache, spec, fmt) for fmt, _ in GGUF_FORMATS}
            else:
                ggufs = make_gguf(llama, spec, files, gguf_dir)
            for fmt, data in ggufs.items():
                hosted[hosted_path(spec.name, gguf_file(spec.name, fmt))] = data
                write_bytes(os.path.join(gguf_dir, gguf_file(spec.name, fmt)), data)
            hf_dir = os.path.join(work, "hf-" + spec.name, spec.name)
            for name in HF_FILES:
                write_bytes(os.path.join(hf_dir, name), files[name])
            ctx = ModelContext(spec, files, ggufs, hf_dir, gguf_dir, prompt_ids, llama, build, versions, work)
            small.update(model_fixtures(ctx, torch_only, measure, report))
    small["tiny.json"] = fixturelib.canonical_json(suite_sidecar(tok_files, prompt_ids, build, versions)).encode()
    return Output(hosted, small, report)


def cached_gguf(cache: str, spec: ModelSpec, fmt: str) -> bytes:
    name = gguf_file(spec.name, fmt)
    path = os.path.join(cache, hosted_path(spec.name, name))
    entry = manifest_entry(DEFAULT_MANIFEST, manifest_name(spec.name, name))
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path} is missing; run python tools/reference/fetch_fixtures.py 'llm-tiny-*'")
    with open(path, "rb") as fh:
        data = fh.read()
    if sha256_hex(data) != entry["sha256"]:
        raise SystemExit(f"error: {path} does not match the manifest; fetch it again")
    return data


def committed_build(out: str) -> dict[str, Any]:
    with open(os.path.join(out, "tiny.json"), encoding="utf-8") as fh:
        return json.load(fh)["llama_cpp"]


@dataclasses.dataclass
class ModelContext:
    spec: ModelSpec
    files: dict[str, bytes]
    ggufs: dict[str, bytes]
    hf_dir: str
    gguf_dir: str
    prompt_ids: dict[str, list[int]]
    llama: str | None
    build: dict[str, Any]
    versions: dict[str, str]
    work: str

    def gguf_path(self, fmt: str) -> str:
        return os.path.join(self.gguf_dir, gguf_file(self.spec.name, fmt))

    def torch_model(self, fmt: str, dtype: Any = None) -> TorchModel:
        if fmt == HF_FORMAT:
            return torch_from_hf(self.spec, self.hf_dir, dtype)
        return torch_from_gguf(self.gguf_path(fmt), dtype)


def family(fmt: str) -> str:
    return "f16" if fmt == "f16" else "quant"


def model_fixtures(ctx: ModelContext, torch_only: bool, measure: bool, report: list[str]) -> dict[str, bytes]:
    spec, out = ctx.spec, {}
    types = {fmt: gguf_tensor_types(ctx.gguf_path(fmt)) for fmt, _ in GGUF_FORMATS}
    needed = set(TORCH_CASES) | (set() if torch_only else {(fmt, "f16") for fmt, _ in GGUF_FORMATS})
    runs: dict[tuple[str, str], dict[str, TorchRun]] = {}
    for fmt, cache in [c for c in TORCH_CASES] + sorted(needed - set(TORCH_CASES)):
        tm = ctx.torch_model(fmt)
        runs[(fmt, cache)] = {p.name: torch_greedy(tm, ctx.prompt_ids[p.name], cache == "f16") for p in PROMPTS}
        if (fmt, cache) in TORCH_CASES:
            case = f"torch_{fmt}_kv{cache}"
            sidecar, blob = torch_case(ctx, case, fmt, cache, tm, runs[(fmt, cache)])
            out[f"{spec.name}/{case}.json"] = fixturelib.canonical_json(sidecar).encode()
            out[f"{spec.name}/{case}.safetensors"] = blob
        if measure:
            report.append(measure_f32(ctx, fmt, cache, runs[(fmt, cache)]))
    for p in PROMPTS:
        distinct = len(set(runs[(HF_FORMAT, "f32")][p.name].tokens))
        if distinct < MIN_DISTINCT_TOKENS:
            raise SystemExit(f"error: {spec.name} {p.name}: only {distinct} distinct greedy tokens (degenerate model)")
    if not torch_only:
        for fmt, _ in GGUF_FORMATS:
            lruns = run_llama_cpp(ctx.llama, ctx.gguf_path(fmt), ctx.prompt_ids, ctx.work)
            case = f"llamacpp_{fmt}"
            sidecar, blob = llamacpp_case(ctx, case, fmt, lruns, runs[(fmt, "f16")])
            out[f"{spec.name}/{case}.json"] = fixturelib.canonical_json(sidecar).encode()
            out[f"{spec.name}/{case}.safetensors"] = blob
            report.extend(cross_check(ctx, fmt, lruns, runs[(fmt, "f16")], runs[("f16", "f16")]))
    out[f"{spec.name}/model.json"] = fixturelib.canonical_json(model_sidecar(ctx, types)).encode()
    return out


def torch_case(ctx: ModelContext, case: str, fmt: str, cache: str, tm: TorchModel, runs: dict[str, TorchRun]) -> tuple[dict[str, Any], bytes]:
    spec = ctx.spec
    tensors: dict[str, np.ndarray] = {}
    prompts = []
    for p in PROMPTS:
        r, n = runs[p.name], len(ctx.prompt_ids[p.name])
        tensors[f"logits_{p.name}"] = r.logits.astype(np.float32)
        tensors[f"tokens_{p.name}"] = np.array(r.tokens, dtype=np.int64)
        prompts.append({
            "name": p.name, "n_prompt": n, "logits": f"logits_{p.name}", "tokens": f"tokens_{p.name}",
            "min_gap": round(min(top2_gap(row) for row in r.logits[n - 1:]), 6),
            "distinct_tokens": len(set(r.tokens)),
        })
    file = HF_FILES[1] if fmt == HF_FORMAT else gguf_file(spec.name, fmt)
    data = ctx.files[file] if fmt == HF_FORMAT else ctx.ggufs[fmt]
    window = spec.sliding_window if fmt == HF_FORMAT else None
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "model": spec.name,
        "case": case,
        "description": f"PyTorch f64 reference of {spec.name} ({fmt}) with an {cache} KV cache: logits at every prompt "
                       f"position and every greedy step, {N_PREDICT} greedy tokens per prompt",
        "format": fmt,
        "file": hosted_path(spec.name, file),
        "file_sha256": sha256_hex(data),
        "kv_cache": cache,
        "compute_dtype": "f32",
        "sliding_window": window,
        "prompts": prompts,
        "tensors": tensor_entries(tensors),
        "tolerance": TORCH_TOLERANCES[cache],
        "reference": f"{tm.notes}; in f64 with eager attention and f64 RoPE angles"
                     + ("; keys (after RoPE) and values rounded to f16 before attention" if cache == "f16" else ""),
        "notes": "logits_<prompt> row i < n_prompt is prompt position i; row n_prompt - 1 + k gives token k (row "
                 "n_prompt - 1 + k for k > 0 is the step that fed token k - 1). Stored as f32 (rounded once). Greedy: "
                 "argmax, ties to the lowest id; end-of-text is not special"
                 + ("; the GGUF file has no sliding window (llama.cpp converts Mistral to llama)"
                    if spec.sliding_window and fmt != HF_FORMAT else ""),
        "generator": GENERATOR,
        "versions": ctx.versions,
    }
    return sidecar, serialize(tensors)


def robust_tokens(gaps: np.ndarray, threshold: float) -> int:
    """The number of leading steps whose gap is at least the threshold."""
    below = np.nonzero(gaps < threshold)[0]
    return int(below[0]) if below.size else len(gaps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def top_k_ids(row: np.ndarray, k: int) -> set[int]:
    return set(int(i) for i in np.argsort(-row.astype(np.float64), kind="stable")[:k])


def llamacpp_case(ctx: ModelContext, case: str, fmt: str, lruns: dict[str, LlamaCppRun], truns: dict[str, TorchRun]) -> tuple[dict[str, Any], bytes]:
    """The llama.cpp reference of one GGUF file. Also checks the rule on the PyTorch f64 reference
    of the same file and cache dtype (which stands in for an exact implementation): tokens equal up
    to `robust_tokens`, cosine, top-k; F16 must pass all steps."""
    spec, rule = ctx.spec, LLAMACPP_RULES[family(fmt)]
    tensors: dict[str, np.ndarray] = {}
    prompts = []
    for p in PROMPTS:
        r, t, n = lruns[p.name], truns[p.name], len(ctx.prompt_ids[p.name])
        if r.tokenized != ctx.prompt_ids[p.name]:
            raise SystemExit(f"error: llama.cpp tokenizes {p.name!r} as {r.tokenized}, the HF tokenizer as {ctx.prompt_ids[p.name]}")
        gaps = np.array([top2_gap(row) for row in r.step_logits], dtype=np.float32)
        robust = robust_tokens(gaps, rule["gap_threshold"])
        margin = top_k_margin(r.step_logits[0], rule["top_k"])
        cos = cosine(r.step_logits[0], t.logits[n - 1])
        if fmt == "f16" and robust != N_PREDICT:
            raise SystemExit(f"error: {spec.name} {fmt} {p.name}: a llama.cpp gap is below {rule['gap_threshold']} (D4)")
        if r.tokens[:robust] != t.tokens[:robust]:
            raise SystemExit(f"error: {spec.name} {fmt} {p.name}: PyTorch and llama.cpp differ within the robust tokens")
        if cos < rule["cosine_min"]:
            raise SystemExit(f"error: {spec.name} {fmt} {p.name}: cosine {cos} below {rule['cosine_min']}")
        if margin >= rule["gap_threshold"] and top_k_ids(r.step_logits[0], rule["top_k"]) != top_k_ids(t.logits[n - 1], rule["top_k"]):
            raise SystemExit(f"error: {spec.name} {fmt} {p.name}: top-{rule['top_k']} differs although the margin passes")
        tensors[f"logits_{p.name}"] = r.step_logits[0].astype(np.float32)
        tensors[f"tokens_{p.name}"] = np.array(r.tokens, dtype=np.int64)
        tensors[f"gaps_{p.name}"] = gaps
        prompts.append({
            "name": p.name, "n_prompt": n, "logits": f"logits_{p.name}", "tokens": f"tokens_{p.name}",
            "gaps": f"gaps_{p.name}", "robust_tokens": robust, "top_k_margin": round(margin, 6),
            "compare_top_k": margin >= rule["gap_threshold"],
        })
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "model": spec.name,
        "case": case,
        "description": f"llama.cpp reference of {spec.name} ({fmt}): first-step logits, {N_PREDICT} greedy tokens and "
                       "the top-1/top-2 logit gap at every step per prompt",
        "format": fmt,
        "file": hosted_path(spec.name, gguf_file(spec.name, fmt)),
        "file_sha256": sha256_hex(ctx.ggufs[fmt]),
        "kv_cache": "f16",
        "compute_dtype": "f32",
        "prompts": prompts,
        "tensors": tensor_entries(tensors),
        "rule": rule,
        "reference": f"llama.cpp {ctx.build['commit'][:7]} CPU (tools/reference/llamacpp_logits.cpp): "
                     f"llama_get_logits_ith after llama_process, {THREADS} threads, f16 KV cache, no flash attention",
        "notes": "gaps_<prompt>[k] is the top-1/top-2 gap of the logits that pick token k; logits_<prompt> are those of "
                 "token 0 (the last prompt position). robust_tokens: the leading tokens whose gap is at least "
                 "rule.gap_threshold, the ones a test compares; compare_top_k: whether the first step's top-k margin "
                 "passes the threshold. llama.cpp tokenizes every prompt to the ids of tiny.json",
        "generator": GENERATOR,
        "versions": ctx.versions,
    }
    return sidecar, serialize(tensors)


def model_sidecar(ctx: ModelContext, types: dict[str, dict[str, str]]) -> dict[str, Any]:
    spec, files, ggufs = ctx.spec, ctx.files, ctx.ggufs
    hosted = {name: {"sha256": sha256_hex(files[name]), "size": len(files[name])} for name in HF_FILES}
    gguf = {}
    for fmt, qtype in GGUF_FORMATS:
        name = gguf_file(spec.name, fmt)
        hosted[name] = {"sha256": sha256_hex(ggufs[fmt]), "size": len(ggufs[fmt])}
        counts: dict[str, int] = {}
        for t in types[fmt].values():
            counts[t] = counts.get(t, 0) + 1
        gguf[fmt] = {
            "file": name,
            "command": (f"python -c <convert_bootstrap> <llama.cpp> <hf dir> <pre_tokenizer json> <hf dir> --outfile {name} "
                        f"--outtype f16 (convert_hf_to_gguf.py; tokenizer.ggml.pre = {GGUF_PRE})") if qtype is None
                       else f"llama-quantize {gguf_file(spec.name, 'f16')} {name} {qtype} {QUANT_THREADS}",
            "type_counts": dict(sorted(counts.items())),
            "tensor_types": dict(sorted(types[fmt].items())),
        }
    config = json.loads(files["config.json"])
    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "rms_norm_eps", "rope_parameters", "tie_word_embeddings")
    summary = {k: config[k] for k in keys}
    if "sliding_window" in config:
        summary["sliding_window"] = config["sliding_window"]
    return {
        "schema_version": SCHEMA_VERSION,
        "model": spec.name,
        "description": spec.description,
        "architecture": spec.arch,
        "config": summary,
        "init": {
            "seed": spec.seed,
            "rule": f"per tensor a PCG64 stream seeded with the first 8 bytes (little-endian) of "
                    f"sha256('<model>/<seed>/<tensor name>'); norms uniform {list(NORM_RANGE)}, embedding normal * "
                    f"{EMBED_STD}, matrices normal * gain / sqrt(fan_in) with the gains {GAINS}; rounded to f16, "
                    "|w| < 2^-14 set to 0",
        },
        "files": hosted,
        "gguf": gguf,
        "release": RELEASE,
        "generator": GENERATOR,
        "versions": ctx.versions,
    }


def measure_f32(ctx: ModelContext, fmt: str, cache: str, runs: dict[str, TorchRun]) -> str:
    """PyTorch in f32 (with the f64 RoPE table rounded to f32, as Polypous computes it) on the f64
    reference's tokens, against the f64 logits: the evidence for TORCH_TOLERANCES."""
    tm = ctx.torch_model(fmt, torch.float32)
    tol = TORCH_TOLERANCES[cache]
    worst = frac = 0.0
    for p in PROMPTS:
        r = runs[p.name]
        seq = ctx.prompt_ids[p.name] + r.tokens[:-1]
        with torch.no_grad(), (F16Cache() if cache == "f16" else _Null()):
            l32 = tm.model(torch.tensor([seq])).logits[0].to(torch.float64).numpy()
        d = np.abs(l32 - r.logits)
        worst = max(worst, float(d.max()))
        frac = max(frac, float((d / (tol["atol"] + tol["rtol"] * np.abs(r.logits))).max()))
    return f"f32 vs f64  {ctx.spec.name:12s} {fmt:7s} kv{cache}: max|d| {worst:.2e}, worst element {frac:.3f} of the tolerance"


def cross_check(ctx: ModelContext, fmt: str, lruns: dict[str, LlamaCppRun], truns: dict[str, TorchRun], f16runs: dict[str, TorchRun]) -> list[str]:
    """llama.cpp against the PyTorch f64 reference of the same file (f16 cache), and how far that
    reference is from the F16 file's (the size of the weights' quantization effect)."""
    lines = []
    rule = LLAMACPP_RULES[family(fmt)]
    for p in PROMPTS:
        lr, tr, fr = lruns[p.name], truns[p.name], f16runs[p.name]
        n = len(ctx.prompt_ids[p.name])
        first_div = next((i for i, (a, b) in enumerate(zip(lr.tokens, tr.tokens)) if a != b), None)
        k = N_PREDICT if first_div is None else first_div + 1
        steps = np.abs(tr.logits[n - 1:n - 1 + k] - lr.step_logits[:k]).max()
        prompt = np.abs(tr.logits[:n] - lr.prompt_logits).max()
        quant = np.abs(tr.logits[:n] - fr.logits[:n]).max()
        gaps = np.array([top2_gap(r) for r in lr.step_logits])
        lines.append(
            f"llama.cpp   {ctx.spec.name:12s} {fmt:7s} {p.name:6s} same tokens {k - (first_div is not None):2d}/{N_PREDICT}, "
            f"max|d| prompt {prompt:.2e} steps {steps:.2e} (max|logit| {np.abs(tr.logits).max():.1f}), cos "
            f"{cosine(lr.step_logits[0], tr.logits[n - 1]):.7f}, min gap {gaps.min():.3f}, robust "
            f"{robust_tokens(gaps, rule['gap_threshold'])}, top-5 margin {top_k_margin(lr.step_logits[0], 5):.3f}; "
            f"torch(file) vs torch(f16 file) {quant:.2e}"
        )
    return lines


# =============================================================================================
# Main


def compare_hosted(hosted: dict[str, bytes]) -> list[str]:
    return manifest_problems(DEFAULT_MANIFEST, manifest_entries(hosted))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-cpp", help="llama.cpp checkout at the reference commit")
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="fixtures/cache (training text; model files)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/llm)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--torch-only", action="store_true", help="with --check: no llama.cpp (GGUF files from the cache)")
    parser.add_argument("--report", action="store_true", help="print the llama.cpp/PyTorch cross-check")
    parser.add_argument("--stage", help="also write the model files under their release asset names into this directory "
                                        "(with --check: only if everything matches)")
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
    config = reproducibility_problems()
    if config:
        for line in config:
            print(f"error: {line}", file=sys.stderr)
        print("error: unset the conflicting variables; the generator sets the CPU-independent configuration itself", file=sys.stderr)
        return 2
    if args.torch_only and not args.check:
        print("error: --torch-only only goes with --check", file=sys.stderr)
        return 2
    if not args.torch_only and not args.llama_cpp:
        print("error: --llama-cpp is required (or --check --torch-only)", file=sys.stderr)
        return 2
    llama = os.path.abspath(args.llama_cpp) if args.llama_cpp else None
    result = generate(args.cache, llama, args.torch_only, args.report)
    for line in result.report if (args.report or not args.check) else []:
        print(line)
    if not args.check:
        if os.path.isdir(args.out):
            shutil.rmtree(args.out)
        for rel, data in result.small.items():
            write_bytes(os.path.join(args.out, rel), data)
        for rel, data in result.hosted.items():
            write_bytes(os.path.join(args.cache, rel), data)
        update_manifest(DEFAULT_MANIFEST, manifest_entries(result.hosted))
        print(f"wrote {len(result.small)} files to {args.out} and {len(result.hosted)} model files to "
              f"{os.path.join(args.cache, CACHE_DIR)}; updated the llm-tiny-* entries of {DEFAULT_MANIFEST}")
        stage(args.stage, result.hosted)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        for rel, data in result.small.items():
            write_bytes(os.path.join(tmp, rel), data)
        if args.torch_only:  # the llama.cpp references were not regenerated: compare the rest only
            for rel in fixturelib.list_files(args.out):
                if os.path.basename(rel).startswith("llamacpp_"):
                    write_bytes(os.path.join(tmp, rel), open(os.path.join(args.out, rel), "rb").read())
        problems = fixturelib.compare_trees(args.out, tmp)
    problems += compare_hosted(result.hosted)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s); run python {GENERATOR} --llama-cpp <dir> and commit the result", file=sys.stderr)
        return 1
    skipped = " (llama.cpp references not regenerated: --torch-only)" if args.torch_only else ""
    print(f"ok: {len(result.small)} files match {args.out}, {len(result.hosted)} model files match the manifest{skipped}")
    stage(args.stage, result.hosted)
    return 0


def stage(directory: str | None, hosted: dict[str, bytes]) -> None:
    """The release assets: every model file under the last part of its manifest URL."""
    if not directory:
        return
    for rel, data in sorted(hosted.items()):
        model, file = rel.split("/")[1:]
        write_bytes(os.path.join(directory, hosted_name(model, file)), data)
    print(f"staged {len(hosted)} release assets for {RELEASE} in {directory}")


if __name__ == "__main__":
    sys.exit(main())
