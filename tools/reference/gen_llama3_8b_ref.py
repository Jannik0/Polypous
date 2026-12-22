#!/usr/bin/env python3
"""The M3 exit reference: Meta-Llama-3-8B-Instruct Q4_K_M in llama.cpp (docs/testing-strategy.md §3.16).

    python tools/reference/gen_llama3_8b_ref.py --llama-cpp ../llama.cpp            # writes fixtures/small/llama3_8b/
    python tools/reference/gen_llama3_8b_ref.py --llama-cpp ../llama.cpp --check    # regenerate and compare

Owner decisions D1-D3 of #151 and D3/D4 of #129. In order:

1. **llama.cpp, every candidate prompt** (`CANDIDATES`, a fixed list): BOS + the prompt's text
   tokenized by llama.cpp (compared with the publisher's HF `tokenizer.json`), then 32 greedy tokens
   on the CPU at the reference commit (gen_llm_tiny.py's build), f16 KV cache, context 512 (the exit
   check's context), 4 threads, through `llamacpp_logits.cpp`.
2. **The f64 reference** (#151 D1): transformers' `LlamaDecoderLayer`s in f64 on the same file, one
   layer at a time (each layer's tensors dequantized by gguf-py 0.19.0 and freed before the next),
   keys and values rounded to f16 (gen_llm_tiny.py's `f64_kvf16`), the prompt and llama.cpp's first
   31 greedy tokens teacher-forced in one pass. `test_gen_llama3_8b_ref.py` proves the loop on a tiny
   model: it reproduces that model's PyTorch case of §3.13 bit for bit.
3. **The threshold**: 2x llama.cpp's largest absolute error on a top-1 or top-2 logit (llama.cpp's
   top-1 and top-2 ids at a step, against the f64 reference's logits at those ids) over every
   candidate and step, rounded up to 0.1, at least 0.5.
4. **The prompts** (#151 D2): the first 3 candidates whose 32 steps all have a top-1/top-2 gap at or
   above the threshold and whose 32 tokens hold no end-of-generation id (llama.cpp's EOG set of the
   file). Fewer than 3: the script fails. The first step's margins between ranks k and k + 1
   (k = 1..5) are recorded: Part B's clear-ranks check compares the top-k sets where they pass.

It writes `suite.json` (the threshold, its measurement, every candidate and why it was or wasn't
selected, the model, the llama.cpp build, versions) and one case per selected prompt
(`<name>.json` + `<name>.safetensors`: the prompt's ids, the 32 tokens, the gap at every step and
the full first-step logits). The model is the manifest entry `tokenizer-llama3-model.gguf`
(`fetch_fixtures.py tokenizer-llama3-model.gguf`, about 4.9 GB, SHA-256 checked); the HF tokenizer is
`tokenizer-llama3-tokenizer.json` (gated: `--skip-hf-tokenizer` runs without it and says so).
Measured in the cloud (4 vCPU): 9 to 12 minutes, the largest process at 7.9 GiB resident (the model file's
mapped pages included); see docs/testing-strategy.md §3.16.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402

# The CPU-independent configuration of gen_llm_tiny.py, before torch is imported (as a program only).
ENV_CONFLICTS = fixturelib.pin_torch_cpu_environment() if __name__ == "__main__" else []

import gen_llm_tiny as tiny  # noqa: E402
import gen_tokenizer as gtok  # noqa: E402

GENERATOR = "tools/reference/gen_llama3_8b_ref.py"
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "llama3_8b")
LLAMA_POLYP = os.path.join(REPO, "polyps", "llama.polyp")
SCHEMA_VERSION = 1
MODEL_NAME = "llama3_8b"
SUITE = "suite.json"
MODEL_ENTRY = "tokenizer-llama3-model.gguf"
HF_TOKENIZER_ENTRY = "tokenizer-llama3-tokenizer.json"

N_PREDICT = 32
N_CTX = 512  # #129 D3: the exit check's context
THREADS = 4
KV_CACHE = "f16"
SELECT = 3
THRESHOLD_FACTOR = 2.0
THRESHOLD_STEP = 0.1
THRESHOLD_MIN = 0.5
TOP_K = 5
COSINE_MIN_LLAMACPP = 0.995  # #151 D6: against llama.cpp, as §3.13 for the tiny models' quantized formats
COSINE_MIN_F64 = 0.999  # #151 D6: against the f64 reference's first-step logits
F64_SUFFIX = "_f64"  # a selected prompt's f64 case: <name>_f64.{json,safetensors}
LM_HEAD_ROWS = 8192  # output rows dequantized at a time (a full Q6_K output matrix in f64 is 4.2 GB)

# The candidates, in the order the rule takes them (#151 D2): plain English text completions with
# predictable continuations, public domain (the sources named) or written for this list.
CANDIDATES: tuple[tuple[str, str], ...] = (
    ("gettysburg", "Four score and seven years ago our fathers brought forth on this continent"),  # Lincoln, 1863
    ("genesis", "In the beginning God created the heaven and the earth. And the earth was without form"),  # KJV, 1611
    ("counting", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"),
    ("weekdays", "The days of the week are Monday, Tuesday, Wednesday,"),
    ("months", "The twelve months of the year are January, February, March,"),
    ("alphabet", "The letters of the English alphabet are A, B, C, D, E, F,"),
    ("constitution", "We the People of the United States, in Order to form a more perfect Union,"),  # 1787
    ("declaration", "We hold these truths to be self-evident, that all men are created equal,"),  # 1776
    ("twinkle", "Twinkle, twinkle, little star, how I wonder what you are! Up above the world so high,"),  # J. Taylor, 1806
    ("hamlet", "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer"),  # Shakespeare
    ("lamb", "Mary had a little lamb, its fleece was white as snow; and everywhere that Mary went,"),  # S. J. Hale, 1830
    ("planets", "The planets of the solar system, in order from the Sun, are Mercury, Venus, Earth,"),
)


def manifest_file(cache: str, entry: str) -> tuple[str, dict[str, Any]]:
    e = tiny.manifest_entry(tiny.DEFAULT_MANIFEST, entry)
    return os.path.join(cache, e["path"]), e


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def polyp_eog_texts() -> list[str]:
    """The `eog_tokens` of llama.polyp's tokenizer section (the nine end-of-generation texts)."""
    with open(LLAMA_POLYP, encoding="utf-8") as fh:
        m = re.search(r'"eog_tokens"\s*:\s*(\[[^\]]*\])', fh.read())
    if m is None:
        raise SystemExit(f"error: {LLAMA_POLYP} has no eog_tokens list")
    return list(json.loads(m.group(1)))


# =============================================================================================
# llama.cpp


@dataclasses.dataclass
class LlamaCppRun:
    tokenized: list[int]
    tokens: list[int]
    step_logits: Any  # [N_PREDICT, vocab] f32


def run_logits(llama: str, gguf_path: str, prompts: list[tuple[str, list[int]]], work: str, n_ctx: int | None) -> list[LlamaCppRun]:
    """`llamacpp_logits.cpp` on (text, ids) prompts; keeps the step logits (row 0: the last prompt
    position)."""
    np = tiny.np
    txt = os.path.join(work, "prompts.txt")
    with open(txt, "w", encoding="ascii", newline="\n") as fh:
        for text, ids in prompts:
            fh.write(text.encode("utf-8").hex() + " " + " ".join(map(str, ids)) + "\n")
    out = os.path.join(work, "logits.bin")
    cmd = [os.path.join(llama, tiny.BUILD_DIR, tiny.LOGITS_PROGRAM), gguf_path, str(THREADS), str(N_PREDICT), txt, out]
    tiny.run(cmd + ([str(n_ctx)] if n_ctx is not None else []))
    runs = []
    with open(out, "rb") as fh:
        for _ in prompts:
            n_prompt, n_vocab, n_tok = struct.unpack("<3i", fh.read(12))
            tokenized = list(struct.unpack(f"<{n_tok}i", fh.read(4 * n_tok)))
            fh.seek(4 * n_prompt * n_vocab, os.SEEK_CUR)  # the prompt rows: not used here
            tokens = list(struct.unpack(f"<{N_PREDICT}i", fh.read(4 * N_PREDICT)))
            logits = np.frombuffer(fh.read(4 * N_PREDICT * n_vocab), dtype="<f4").reshape(N_PREDICT, n_vocab).copy()
            runs.append(LlamaCppRun(tokenized, tokens, logits))
        if fh.read(1):
            raise SystemExit(f"error: {out} has trailing bytes")
    os.remove(out)
    return runs


def tokenize(llama: str, gguf_path: str, texts: list[str]) -> tuple[list[list[int]], list[int], int]:
    """llama.cpp's ids (add_special = true, parse_special = false), its EOG set and BOS, through
    gen_tokenizer.py's `llamacpp_tokenize.cpp` (a vocabulary-only load)."""
    exe = gtok.build_llama_cpp(llama)
    vocab = gtok.LlamaVocab(exe, gguf_path)
    ids = vocab.tokenize_many([(t, True, False) for t in texts])
    return ids, sorted(vocab.eog), vocab.bos


def hf_tokenize(path: str, texts: list[str]) -> list[list[int]]:
    tok = tiny.tokenizers.Tokenizer.from_file(path)
    return [list(tok.encode(t).ids) for t in texts]


# =============================================================================================
# The f64 reference, one layer at a time


class GgufModel:
    """A Llama-architecture GGUF file as transformers' LlamaConfig and per-layer state dicts in f64,
    dequantized by gguf-py on demand (gen_llm_tiny.torch_from_gguf's interpretation: q/k rows
    unpermuted, `rope_freqs.weight` dividing the frequencies, tied embeddings without `output.weight`)."""

    def __init__(self, path: str):
        import gguf

        self.gguf = gguf
        self.reader = gguf.GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}
        arch = tiny.gguf_field(self.reader, "general.architecture")
        if arch != "llama":
            raise SystemExit(f"error: {path}: architecture {arch!r}, expected 'llama'")

        def meta(key: str, default: Any = None) -> Any:
            full = f"llama.{key}"
            return tiny.gguf_field(self.reader, full) if full in self.reader.fields else default

        self.n_head, self.n_kv = int(meta("attention.head_count")), int(meta("attention.head_count_kv"))
        self.hidden = int(meta("embedding_length"))
        self.head_dim = int(meta("attention.key_length", self.hidden // self.n_head))
        if int(meta("attention.value_length", self.head_dim)) != self.head_dim or int(meta("rope.dimension_count")) != self.head_dim:
            raise SystemExit(f"error: {path}: key/value lengths and RoPE dims differ")
        self.n_layer = int(meta("block_count"))
        self.vocab = int(meta("vocab_size", len(tiny.gguf_field(self.reader, "tokenizer.ggml.tokens"))))
        self.eps = float(meta("attention.layer_norm_rms_epsilon"))
        self.rope_base = float(meta("rope.freq_base"))
        self.tied = "output.weight" not in self.tensors
        self.freq_factors = self.f32("rope_freqs.weight") if "rope_freqs.weight" in self.tensors else None
        self.config = tiny.transformers.LlamaConfig(
            vocab_size=self.vocab, hidden_size=self.hidden, intermediate_size=int(meta("feed_forward_length")),
            num_hidden_layers=self.n_layer, num_attention_heads=self.n_head, num_key_value_heads=self.n_kv,
            head_dim=self.head_dim, max_position_embeddings=int(meta("context_length")), rms_norm_eps=self.eps,
            rope_parameters={"rope_type": "default", "rope_theta": self.rope_base},
            tie_word_embeddings=self.tied, attn_implementation="eager",
        )
        known = {"token_embd.weight", "output_norm.weight", "output.weight", "rope_freqs.weight"}
        for name in self.tensors:
            parts = name.split(".", 2)
            if name not in known and not (parts[0] == "blk" and len(parts) == 3 and parts[2] in tiny.GGUF_LAYER_NAMES
                                          and 0 <= int(parts[1]) < self.n_layer):
                raise SystemExit(f"error: {path}: unexpected tensor {name!r}")

    def f32(self, name: str, rows: Any = None) -> Any:
        """The tensor (or some of its rows) dequantized by gguf-py, as f32 in transformers' layout."""
        np = tiny.np
        t = self.tensors[name]
        shape = [int(n) for n in reversed(t.shape.tolist())]
        data = t.data if rows is None else t.data[rows]
        if rows is not None:
            shape[0] = data.shape[0]
        return np.array(self.gguf.quants.dequantize(data, t.tensor_type), dtype=np.float32).reshape(shape)  # a writable copy

    def f64(self, name: str, rows: Any = None) -> Any:
        torch = tiny.torch
        return torch.from_numpy(self.f32(name, rows)).to(torch.float64)

    def layer(self, i: int) -> Any:
        """transformers' LlamaDecoderLayer `i` in f64 with this file's weights."""
        torch = tiny.torch
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer

        state = {}
        for gname, hname in tiny.GGUF_LAYER_NAMES.items():
            value = self.f32(f"blk.{i}.{gname}")
            if gname == "attn_q.weight":
                value = tiny.unpermute(value, self.n_head)
            elif gname == "attn_k.weight":
                value = tiny.unpermute(value, self.n_kv)
            state[hname] = torch.from_numpy(tiny.np.ascontiguousarray(value)).to(torch.float64)
        with torch.device("meta"):
            layer = LlamaDecoderLayer(self.config, i)
        missing, unexpected = layer.load_state_dict(state, strict=True, assign=True)
        if missing or unexpected:
            raise SystemExit(f"error: layer {i}: missing {missing}, unexpected {unexpected}")
        return layer.eval()


def f64_logits(path: str, seqs: list[list[int]], f16_cache: bool, lm_head_rows: int = LM_HEAD_ROWS,
               progress: bool = False) -> list[Any]:
    """The logits (f64, [len(seq), vocab]) of every position of every sequence in one teacher-forced
    pass each: transformers' LlamaModel.forward taken apart so that each layer is built, applied to
    every sequence and freed before the next (the same modules and calls, in f64: embedding, causal
    mask, f64 RoPE angles of gen_llm_tiny.F64Rotary, the decoder layers, the final RMSNorm, lm_head).
    `f16_cache` rounds keys (after RoPE) and values to f16 before attention (gen_llm_tiny.F16Cache)."""
    torch = tiny.torch
    from transformers.masking_utils import create_causal_mask
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    m = GgufModel(path)
    rotary = tiny.F64Rotary(tiny.inv_freq_f64(m.head_dim, m.rope_base, None, m.freq_factors))
    states, masks, pos_embs, pos_ids = [], [], [], []
    for seq in seqs:
        ids = tiny.np.array(seq, dtype=tiny.np.int64)
        uniq, inverse = tiny.np.unique(ids, return_inverse=True)
        h = m.f64("token_embd.weight", uniq)[torch.from_numpy(inverse)][None]  # embedding rows: an exact gather
        position_ids = torch.arange(len(seq))[None]
        states.append(h)
        pos_ids.append(position_ids)
        masks.append(create_causal_mask(config=m.config, inputs_embeds=h, attention_mask=None, cache=None,
                                        position_ids=position_ids))
        pos_embs.append(rotary(h, position_ids))
    ctx = tiny.F16Cache() if f16_cache else tiny._Null()
    with torch.no_grad(), ctx:
        for i in range(m.n_layer):
            t0 = time.monotonic()
            layer = m.layer(i)
            for s in range(len(seqs)):
                states[s] = layer(states[s], attention_mask=masks[s], position_ids=pos_ids[s], cache=None,
                                  use_cache=False, position_embeddings=pos_embs[s])
            del layer
            if progress:
                print(f"  f64 layer {i + 1}/{m.n_layer}: {time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)
        with torch.device("meta"):
            norm = LlamaRMSNorm(m.hidden, eps=m.eps)
        norm.load_state_dict({"weight": m.f64("output_norm.weight")}, strict=True, assign=True)
        hidden = [norm(h)[0] for h in states]
        del states
        head = "token_embd.weight" if m.tied else "output.weight"
        out = [torch.empty((len(seq), m.vocab), dtype=torch.float64) for seq in seqs]
        for r0 in range(0, m.vocab, lm_head_rows):
            r1 = min(r0 + lm_head_rows, m.vocab)
            w = m.f64(head, slice(r0, r1))
            for s, h in enumerate(hidden):
                out[s][:, r0:r1] = torch.nn.functional.linear(h, w)  # nn.Linear(bias=False).forward
            del w
    return [o.numpy() for o in out]


# =============================================================================================
# Selection and fixtures


def round_up(x: float, step: float) -> float:
    """x rounded up to a multiple of step (exact for the decimal step: computed in tenths)."""
    n = math.ceil(round(x / step, 9))
    return round(n * step, 10)


def top2(row: Any) -> tuple[int, int]:
    order = tiny.np.argsort(-row.astype(tiny.np.float64), kind="stable")
    return int(order[0]), int(order[1])


@dataclasses.dataclass
class Candidate:
    name: str
    text: str
    ids: list[int]
    run: LlamaCppRun
    gaps: Any = None  # f32 [N_PREDICT]
    margins: list[float] = dataclasses.field(default_factory=list)  # first step, ranks k / k + 1, k = 1..TOP_K
    eog_steps: list[int] = dataclasses.field(default_factory=list)
    errors: Any = None  # f64 [N_PREDICT, 2]: |llama.cpp - f64| at llama.cpp's top-1 and top-2 ids
    f64_rows: Any = None  # f64 [N_PREDICT, vocab]


def measure(c: Candidate, ref: Any, eog: list[int]) -> None:
    np = tiny.np
    n = len(c.ids)
    c.f64_rows = ref[n - 1:]
    c.gaps = np.array([tiny.top2_gap(row) for row in c.run.step_logits], dtype=np.float32)
    c.margins = [tiny.top_k_margin(c.run.step_logits[0], k) for k in range(1, TOP_K + 1)]
    c.eog_steps = [k for k, t in enumerate(c.run.tokens) if t in eog]
    errs = []
    for k, row in enumerate(c.run.step_logits):
        a, b = top2(row)
        errs.append([abs(float(row[a]) - float(c.f64_rows[k, a])), abs(float(row[b]) - float(c.f64_rows[k, b]))])
    c.errors = np.array(errs, dtype=np.float64)


def threshold_of(cands: list[Candidate]) -> tuple[float, dict[str, Any]]:
    worst = max(((float(c.errors[k].max()), c.name, k, int(c.errors[k].argmax())) for c in cands for k in range(N_PREDICT)),
                key=lambda x: x[0])
    err, name, step, which = worst
    c = next(x for x in cands if x.name == name)
    token = top2(c.run.step_logits[step])[which]
    value = max(THRESHOLD_MIN, round_up(THRESHOLD_FACTOR * err, THRESHOLD_STEP))
    return value, {"candidate": name, "step": step, "rank": which + 1, "token_id": token, "error": round(err, 6)}


def reason(c: Candidate, threshold: float) -> str:
    why = []
    low = [k for k in range(N_PREDICT) if float(c.gaps[k]) < threshold]
    if low:
        why.append(f"gap below the threshold at steps {low}")
    if c.eog_steps:
        why.append(f"end-of-generation id at steps {c.eog_steps}")
    return "; ".join(why)


def cosine(a: Any, b: Any) -> float:
    return tiny.cosine(a, b)


def top_k_list(row: Any, k: int) -> list[int]:
    return [int(i) for i in tiny.np.argsort(-row.astype(tiny.np.float64), kind="stable")[:k]]


def clear_ranks(margins: list[float], threshold: float) -> list[int]:
    """The k (1..TOP_K) whose first-step margin between ranks k and k + 1 is at least the threshold:
    the top-k sets Part B compares (#151 D6)."""
    return [k for k, m in enumerate(margins, 1) if m >= threshold]


def build(llama: str, cache: str, skip_hf: bool, versions: dict[str, str], report: list[str]) -> dict[str, bytes]:
    np = tiny.np
    path, entry = manifest_file(cache, MODEL_ENTRY)
    if not os.path.isfile(path):
        raise SystemExit(f"error: {path} is missing (python tools/reference/fetch_fixtures.py {MODEL_ENTRY})")
    t0 = time.monotonic()
    if sha256_file(path) != entry["sha256"]:
        raise SystemExit(f"error: {path} does not have the manifest's SHA-256")
    build_record = tiny.build_llama_cpp(llama)

    texts = [t for _, t in CANDIDATES]
    ids, eog, bos = tokenize(llama, path, texts)
    for (name, _), x in zip(CANDIDATES, ids):
        if not x or x[0] != bos:
            raise SystemExit(f"error: llama.cpp does not start {name!r} with BOS")
    vocab_texts = tiny.gguf_field(gtok_reader(path), "tokenizer.ggml.tokens")
    polyp_eog = sorted({vocab_texts.index(t) for t in polyp_eog_texts() if t in vocab_texts})
    if any(i not in eog for i in polyp_eog):
        raise SystemExit(f"error: llama.cpp's EOG set {eog} lacks llama.polyp's {polyp_eog}")
    hf_path, hf_entry = manifest_file(cache, HF_TOKENIZER_ENTRY)
    if skip_hf:
        print(f"warning: llama.cpp's tokenization is not compared with {HF_TOKENIZER_ENTRY} (--skip-hf-tokenizer)", file=sys.stderr)
    else:
        if not os.path.isfile(hf_path) or sha256_file(hf_path) != hf_entry["sha256"]:
            raise SystemExit(f"error: {hf_path} is missing or differs from the manifest (fetch_fixtures.py "
                             f"{HF_TOKENIZER_ENTRY}; gated) - or pass --skip-hf-tokenizer")
        for (name, _), a, b in zip(CANDIDATES, ids, hf_tokenize(hf_path, texts)):
            if a != b:
                raise SystemExit(f"error: {name!r}: llama.cpp tokenizes {a}, the HF tokenizer {b}")
        print(f"llama.cpp's tokenization equals {HF_TOKENIZER_ENTRY} on all {len(texts)} candidates", file=sys.stderr)

    with tempfile.TemporaryDirectory() as work:
        runs = run_logits(llama, path, [(t, x) for t, x in zip(texts, ids)], work, N_CTX)
    for (name, _), x, r in zip(CANDIDATES, ids, runs):
        if r.tokenized != x:
            raise SystemExit(f"error: {name!r}: the logits program tokenizes {r.tokenized}, the tokenize program {x}")
    t1 = time.monotonic()
    print(f"llama.cpp: {len(runs)} candidates in {t1 - t0:.0f} s (with the hash and the build)", file=sys.stderr)

    cands = [Candidate(n, t, x, r) for (n, t), x, r in zip(CANDIDATES, ids, runs)]
    tiny.torch.set_num_threads(tiny.THREADS_TORCH)
    refs = f64_logits(path, [c.ids + c.run.tokens[:-1] for c in cands], True, progress=True)
    for c, ref in zip(cands, refs):
        measure(c, ref, eog)
    del refs
    print(f"f64 reference: {time.monotonic() - t1:.0f} s", file=sys.stderr)

    threshold, worst = threshold_of(cands)
    passing = [c for c in cands if not reason(c, threshold)]
    for c in cands:
        f64_equal = sum(int(np.argmax(row)) == t for row, t in zip(c.f64_rows, c.run.tokens))
        report.append(f"{c.name:13s} min gap {float(c.gaps.min()):7.3f} (step {int(c.gaps.argmin()):2d})  margins k/k+1 "
                      f"{' '.join(f'{m:6.3f}' for m in c.margins)}  max error {float(c.errors.max()):.4f}  "
                      f"f64: cosine {cosine(c.run.step_logits[0], c.f64_rows[0]):.6f}, {f64_equal}/{N_PREDICT} tokens  "
                      f"{reason(c, threshold) or 'passes'}")
    report.append(f"threshold {threshold} (2 x {worst['error']} at {worst['candidate']} step {worst['step']}, "
                  f"top-{worst['rank']} id {worst['token_id']})")
    if len(passing) < SELECT:
        raise SystemExit(f"error: only {len(passing)} of {len(cands)} candidates pass the threshold {threshold} "
                         f"(#151 D2 needs {SELECT}):\n" + "\n".join(report))
    selected = passing[:SELECT]

    out: dict[str, bytes] = {}
    for c in selected:
        logits0, f64_0 = c.run.step_logits[0], c.f64_rows[0]
        f64_tokens = [int(np.argmax(row)) for row in c.f64_rows]
        cos = cosine(logits0, f64_0)
        ranks = clear_ranks(c.margins, threshold)
        sets_equal = all(set(top_k_list(logits0, k)) == set(top_k_list(f64_0, k)) for k in ranks)
        overlap = len(set(top_k_list(logits0, TOP_K)) & set(top_k_list(f64_0, TOP_K)))
        if f64_tokens != c.run.tokens or cos < COSINE_MIN_LLAMACPP or not sets_equal:
            raise SystemExit(f"error: {c.name}: the f64 reference fails the exit rule against llama.cpp "
                             f"(tokens equal: {f64_tokens == c.run.tokens}, cosine {cos}, clear-ranks sets equal: {sets_equal}):\n"
                             + "\n".join(report))
        f64_32 = f64_0.astype(np.float32)
        cos32 = cosine(f64_32, f64_0)
        if cos32 < 1 - 1e-12:
            raise SystemExit(f"error: {c.name}: the f64 logits rounded to f32 have cosine {cos32} with themselves")
        report.append(f"{c.name}: f64 vs llama.cpp: tokens equal, cosine {cos:.9f} (1 - cos = {1 - cos:.3e}, "
                      f"{(1 - cos) / (1 - COSINE_MIN_LLAMACPP):.3f} of the allowed {1 - COSINE_MIN_LLAMACPP:g}), clear ranks "
                      f"{ranks} (smallest margin used {min((c.margins[k - 1] for k in ranks), default=float('nan')):.3f}), "
                      f"top-{TOP_K} overlap {overlap}")
        f64_tensors = {"logits": f64_32}
        f64_case = {
            "schema_version": SCHEMA_VERSION,
            "model": MODEL_NAME,
            "case": c.name + F64_SUFFIX,
            "prompt": c.name,
            "description": f"f64 reference of Meta-Llama-3-8B-Instruct Q4_K_M for the prompt {c.name!r}: the first "
                           "step's logits (the last prompt position), rounded once to f32",
            "tensors": tiny.tensor_entries(f64_tensors),
            "logits": "logits",
            "cosine_min": COSINE_MIN_F64,
            "reference": "suite.json's f64_reference (one teacher-forced pass of the prompt and llama.cpp's tokens; "
                         "row n_prompt - 1)",
            "notes": "A test's first-step logits must have cosine similarity at least cosine_min with logits (#151 D6). "
                     "The llama.cpp case <prompt>.json holds the tokens and llama.cpp's own logits",
            "generator": GENERATOR,
            "versions": versions,
        }
        out[c.name + F64_SUFFIX + ".json"] = fixturelib.canonical_json(f64_case).encode()
        out[c.name + F64_SUFFIX + ".safetensors"] = tiny.serialize(f64_tensors)
        tensors = {"logits": logits0.astype(np.float32), "tokens": np.array(c.run.tokens, dtype=np.int64),
                   "gaps": c.gaps.astype(np.float32)}
        case = {
            "schema_version": SCHEMA_VERSION,
            "model": MODEL_NAME,
            "case": c.name,
            "description": f"llama.cpp reference of Meta-Llama-3-8B-Instruct Q4_K_M for the prompt {c.name!r}: "
                           f"{N_PREDICT} greedy tokens, the top-1/top-2 gap at every step, the first step's logits",
            "text": c.text,
            "ids": c.ids,
            "n_prompt": len(c.ids),
            "tensors": tiny.tensor_entries(tensors),
            "logits": "logits",
            "tokens": "tokens",
            "gaps": "gaps",
            "min_gap": round(float(c.gaps.astype(np.float64).min()), 6),
            "top_k_margins": [round(m, 6) for m in c.margins],
            "clear_ranks": ranks,
            "f64_reference": {
                "tokens_equal": True,
                "cosine": round(cos, 9),
                "clear_ranks_equal": True,
                "top_k_overlap": overlap,
                "max_error": round(float(c.errors.max()), 6),
            },
            "notes": "gaps[k] is the top-1/top-2 gap of the logits that pick tokens[k]; logits are those of tokens[0] "
                     "(the last prompt position), F32 [vocab]. ids: BOS and llama.cpp's tokenization of text. "
                     "top_k_margins[k - 1]: the first step's margin between ranks k and k + 1, k = 1..5; clear_ranks: "
                     "the k whose margin is at least suite.json's threshold, the top-k sets a test compares. "
                     "f64_reference: the f64 run's agreement with this case (information; its first-step logits "
                     "are the case <name>_f64)",
            "generator": GENERATOR,
            "versions": versions,
        }
        out[c.name + ".json"] = fixturelib.canonical_json(case).encode()
        out[c.name + ".safetensors"] = tiny.serialize(tensors)

    suite = {
        "schema_version": SCHEMA_VERSION,
        "description": "The M3 exit reference: Meta-Llama-3-8B-Instruct Q4_K_M in llama.cpp on the CPU, the gap "
                       "threshold measured against an f64 reference, and the prompts it selects "
                       "(docs/testing-strategy.md 3.16; #151 D1-D3)",
        "model": {"entry": MODEL_ENTRY, "file": entry["path"], "sha256": entry["sha256"], "size": entry["size"],
                  "vocab_size": int(runs[0].step_logits.shape[1])},
        "tokenizer": {"bos": bos, "eog": eog, "hf_entry": HF_TOKENIZER_ENTRY, "hf_sha256": hf_entry["sha256"],
                      "add_bos": True, "parse_special": False},
        "n_predict": N_PREDICT,
        "n_ctx": N_CTX,
        "kv_cache": KV_CACHE,
        "threads": THREADS,
        "threshold": {
            "value": threshold,
            "rule": f"{THRESHOLD_FACTOR:g} x llama.cpp's largest absolute error on a top-1 or top-2 logit (its own top-1 "
                    f"and top-2 ids at each step, against the f64 reference) over every candidate and step, rounded "
                    f"up to {THRESHOLD_STEP:g}, at least {THRESHOLD_MIN:g}",
            "max_error": worst,
        },
        "selection": f"the first {SELECT} candidates, in order, whose {N_PREDICT} gaps are all at least the "
                     "threshold and whose tokens hold no id of tokenizer.eog",
        "candidates": [{
            "name": c.name, "text": c.text, "ids": c.ids, "tokens": c.run.tokens,
            "min_gap": round(float(c.gaps.astype(np.float64).min()), 6), "min_gap_step": int(c.gaps.argmin()),
            "top_k_margins": [round(m, 6) for m in c.margins], "eog_steps": c.eog_steps,
            "max_error": round(float(c.errors.max()), 6),
            "f64_cosine": round(cosine(c.run.step_logits[0], c.f64_rows[0]), 6),
            "selected": c in selected,
            "reason": "selected" if c in selected else (reason(c, threshold) or f"passes, after the first {SELECT}"),
        } for c in cands],
        "selected": [c.name for c in selected],
        "rule": {"tokens": N_PREDICT, "cosine_min_llamacpp": COSINE_MIN_LLAMACPP, "cosine_min_f64": COSINE_MIN_F64,
                 "top_k": TOP_K, "clear_ranks_margin": threshold,
                 "n_ctx": N_CTX, "kv_cache": KV_CACHE},
        "f64_reference": "transformers 5.24.1 LlamaDecoderLayer, LlamaRMSNorm and lm_head in f64 on the file's tensors "
                         "dequantized by gguf-py (q/k rows unpermuted), one layer at a time; eager attention, RoPE "
                         "angles in f64, keys (after RoPE) and values rounded to f16; the prompt and llama.cpp's first "
                         f"{N_PREDICT - 1} tokens teacher-forced in one pass. As transformers computes it, RMSNorm "
                         "normalizes and softmax runs in f32 inside the f64 model",
        "llama_cpp": dict(build_record, n_ctx=N_CTX, threads=THREADS, kv_cache=KV_CACHE,
                          tokenize_program=gtok.llama_build_record()["program"]),
        "torch_config": tiny.torch_config(),
        "generator": GENERATOR,
        "versions": versions,
    }
    out[SUITE] = fixturelib.canonical_json(suite).encode()
    return out


def gtok_reader(path: str) -> Any:
    import gguf

    return gguf.GGUFReader(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-cpp", required=True, help="a llama.cpp checkout at the reference commit")
    parser.add_argument("--cache", default=tiny.DEFAULT_CACHE, help="fixtures/cache (the model and the HF tokenizer)")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/llama3_8b)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--skip-hf-tokenizer", action="store_true",
                        help=f"don't compare llama.cpp's tokenization with {HF_TOKENIZER_ENTRY} (gated); changes no output")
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
    report: list[str] = []
    files = build(os.path.abspath(args.llama_cpp), args.cache, args.skip_hf_tokenizer, tiny.installed_versions(), report)
    print("\n".join(report), file=sys.stderr)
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
