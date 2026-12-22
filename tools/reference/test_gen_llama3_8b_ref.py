#!/usr/bin/env python3
"""Tests for gen_llama3_8b_ref.py.

The standard-library part (the threshold's rounding, the candidate list) runs everywhere. The f64
layer loop is proven on the tiny models of gen_llm_tiny.py (docs/testing-strategy.md §3.13, §3.16):
run on their GGUF files, it reproduces their PyTorch cases bit for bit, with the f16 and the f32 KV
cache, tied (`llama_gqa`, with `rope_freqs.weight`) and untied (`llama_mha`) embeddings, and the
output matrix dequantized in chunks. That part needs the pinned PyTorch environment and the tiny
models in fixtures/cache/ (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`), so it runs
where the generator runs, not in CI.

Run with: python -m unittest discover -s tools/reference -v
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import gen_llama3_8b_ref as ref  # noqa: E402
import gen_llm_tiny as tiny  # noqa: E402

# (model, GGUF format, PyTorch case) pairs of §3.13 the loop must reproduce.
TINY_CASES = (
    ("llama_gqa", "q4_k_m", "torch_q4_k_m_kvf16"),
    ("llama_gqa", "f16", "torch_f16_kvf32"),
    ("llama_mha", "q4_k_m", "torch_q4_k_m_kvf16"),
    ("llama_mha", "q6_k", "torch_q6_k_kvf32"),
)
CHUNK = 96  # output rows per chunk in the test: the 512-row output matrix in 6 chunks, the last one short

# Run in a fresh process (the CPU-independent configuration must be set before torch is imported):
# argv[1] is a JSON list of [gguf path, f16 cache, [sequences]], argv[2] the output .npz path.
CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[3])
import fixturelib
fixturelib.pin_torch_cpu_environment()
import gen_llm_tiny as tiny
import gen_llama3_8b_ref as ref
problems = tiny.reproducibility_problems()
if problems:
    raise SystemExit("; ".join(problems))
tiny.torch.set_num_threads(tiny.THREADS_TORCH)
jobs = json.loads(sys.argv[1])
arrays = {}
for j, (path, f16, seqs) in enumerate(jobs):
    for s, logits in enumerate(ref.f64_logits(path, seqs, f16, lm_head_rows=int(sys.argv[4]))):
        arrays[f"{j}_{s}"] = logits
tiny.np.savez(sys.argv[2], **arrays)
"""


class StdlibTest(unittest.TestCase):
    def test_round_up(self) -> None:
        self.assertEqual(ref.round_up(0.3, 0.1), 0.3)
        self.assertEqual(ref.round_up(0.30000001, 0.1), 0.4)
        self.assertEqual(ref.round_up(0.2 * 3, 0.1), 0.6)  # 0.6000000000000001 is 0.6 in tenths
        self.assertEqual(ref.round_up(1.21, 0.1), 1.3)

    def test_candidates(self) -> None:
        names = [n for n, _ in ref.CANDIDATES]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(10 <= len(names) <= 14)
        for name, text in ref.CANDIDATES:
            self.assertRegex(name, r"^[a-z0-9_]+$")
            self.assertNotEqual(name, os.path.splitext(ref.SUITE)[0])
            self.assertFalse(name.endswith(ref.F64_SUFFIX))
            self.assertEqual(text, text.strip())
            self.assertTrue(text.isascii())

    def test_polyp_eog_texts(self) -> None:
        texts = ref.polyp_eog_texts()
        self.assertEqual(len(texts), 9)
        self.assertIn("<|eot_id|>", texts)
        self.assertIn("<|end_of_text|>", texts)


def _tiny_files_present() -> bool:
    return all(os.path.isfile(os.path.join(tiny.DEFAULT_CACHE, tiny.hosted_path(m, tiny.gguf_file(m, f))))
               for m, f, _ in TINY_CASES)


@unittest.skipUnless(tiny.IMPORT_ERROR is None, "needs the pinned PyTorch environment")
@unittest.skipUnless(_tiny_files_present(), "needs the tiny models in fixtures/cache")
class TinyModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import safetensors.numpy as sn

        np = tiny.np
        with open(os.path.join(tiny.DEFAULT_OUT, "tiny.json"), encoding="utf-8") as fh:
            prompts = [(p["name"], p["ids"]) for p in json.load(fh)["prompts"]]
        cls.prompts = prompts
        cls.want, jobs = [], []
        for model, fmt, case in TINY_CASES:
            with open(os.path.join(tiny.DEFAULT_OUT, model, case + ".safetensors"), "rb") as fh:
                data = sn.load(fh.read())
            with open(os.path.join(tiny.DEFAULT_OUT, model, case + ".json"), encoding="utf-8") as fh:
                f16 = json.load(fh)["kv_cache"] == "f16"
            seqs = [ids + [int(t) for t in data[f"tokens_{name}"][:-1]] for name, ids in prompts]
            cls.want.append([data[f"logits_{name}"] for name, _ in prompts])
            jobs.append([os.path.join(tiny.DEFAULT_CACHE, tiny.hosted_path(model, tiny.gguf_file(model, fmt))), f16, seqs])
        env = {k: v for k, v in os.environ.items() if k not in fixturelib.TORCH_CPU_ENV}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.npz")
            subprocess.run([sys.executable, "-c", CHILD, json.dumps(jobs), out, HERE, str(CHUNK)],
                           check=True, capture_output=True, env=env)
            with np.load(out) as z:
                cls.got = [[z[f"{j}_{s}"] for s in range(len(prompts))] for j in range(len(jobs))]

    def test_reproduces_the_tiny_pytorch_cases_bit_for_bit(self) -> None:
        np = tiny.np
        for (model, fmt, case), got, want in zip(TINY_CASES, self.got, self.want):
            for (name, _), g, w in zip(self.prompts, got, want):
                with self.subTest(model=model, case=case, prompt=name):
                    self.assertEqual(g.shape, w.shape)
                    g32 = g.astype(np.float32)
                    diff = float(np.abs(g32.astype(np.float64) - w.astype(np.float64)).max())
                    self.assertTrue(np.array_equal(g32.view(np.uint32), w.view(np.uint32)), f"max difference {diff}")


class SourceTest(unittest.TestCase):
    def test_logits_program_default_context_unchanged(self) -> None:
        # The tiny fixtures (gen_llm_tiny.py) call the program without N_CTX: their context must stay
        # the prompt's length + N_PREDICT, or their --check would no longer reproduce.
        with open(tiny.LOGITS_SOURCE, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("n_ctx_arg != 0 ? n_ctx_arg : n_prompt + n_predict", src)
        self.assertTrue(re.search(r"argc == 7 \? atoi\(argv\[6\]\) : 0", src))


if __name__ == "__main__":
    unittest.main()
