#!/usr/bin/env python3
"""Tests for gen_llama32_ref.py, on the tiny `llama_gqa` model of gen_llm_tiny.py (same family as
Llama-3.2-1B: grouped queries, tied embeddings, NTK-by-parts RoPE scaling).

Run with: python -m unittest discover -s tools/reference -v
Skips without the pinned PyTorch environment or without the tiny model's HF files in
fixtures/cache/llm-tiny/ (`python tools/reference/fetch_fixtures.py 'llm-tiny-llama_gqa-*'`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import gen_llama32_ref as ref  # noqa: E402
import gen_llm_tiny as tiny  # noqa: E402

MODEL_DIR = os.path.join(tiny.DEFAULT_CACHE, tiny.CACHE_DIR, "llama_gqa")


@unittest.skipUnless(tiny.IMPORT_ERROR is None, "needs the pinned PyTorch environment")
@unittest.skipUnless(all(os.path.isfile(os.path.join(MODEL_DIR, f)) for f in ref.FILES), "needs the tiny model in fixtures/cache")
class TinyModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # As a program in a fresh process: the CPU-independent configuration must be in place
        # before torch is imported, and this test process has imported torch long ago.
        env = {k: v for k, v in os.environ.items() if k not in fixturelib.TORCH_CPU_ENV}
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.join(HERE, "gen_llama32_ref.py"), "--model", MODEL_DIR, "--out", tmp],
                           check=True, capture_output=True, env=env)
            cls.files = {}
            for name in os.listdir(tmp):
                with open(os.path.join(tmp, name), "rb") as fh:
                    cls.files[name] = fh.read()

    def test_output_validates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in self.files.items():
                tiny.write_bytes(os.path.join(tmp, name), data)
            self.assertEqual(sorted(os.listdir(tmp)), sorted(f"{r}{e}" for r, _, _ in ref.RUNS for e in (".json", ".safetensors")))
            self.assertEqual(fixturelib.validate_llama32_dir(tmp), [])

    def test_f64_run_reproduces_the_tiny_reference(self) -> None:
        import safetensors.numpy as sn

        np = tiny.np
        got = sn.load(self.files["f64_kvf32.safetensors"])
        with open(os.path.join(tiny.DEFAULT_OUT, "llama_gqa", "torch_hf_kvf32.safetensors"), "rb") as fh:
            want = sn.load(fh.read())
        for p in tiny.PROMPTS:
            ids = got[f"ids_{p.name}"]
            self.assertTrue(np.array_equal(got[f"tokens_{p.name}"], want[f"tokens_{p.name}"]))
            self.assertTrue(np.array_equal(got[f"logits_{p.name}"], want[f"logits_{p.name}"][:, ids]))

    def test_f32_run_is_within_the_tiny_tolerance(self) -> None:
        import safetensors.numpy as sn

        np = tiny.np
        a, b = sn.load(self.files["f64_kvf32.safetensors"]), sn.load(self.files["f32_kvf32.safetensors"])
        tol = tiny.TORCH_TOLERANCES["f32"]
        for p in tiny.PROMPTS:
            e, x = a[f"logits_{p.name}"].astype(np.float64), b[f"logits_{p.name}"].astype(np.float64)
            self.assertTrue((np.abs(x - e) <= tol["atol"] + tol["rtol"] * np.abs(e)).all())


if __name__ == "__main__":
    unittest.main()
