#!/usr/bin/env python3
"""Tests for gen_llm_tiny.py (docs/testing-strategy.md §3.13).

Run with: python -m unittest discover -s tools/reference -v
The constant and consistency checks need only the standard library (CI runs them); the numeric ones
skip without NumPy or PyTorch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_llm_tiny as g  # noqa: E402

SUITE = os.path.join(g.DEFAULT_OUT, "tiny.json")
HAVE_NUMPY = g.IMPORT_ERROR is None or "numpy" not in str(g.IMPORT_ERROR)
try:
    import numpy as np
except ImportError:
    HAVE_NUMPY = False


def suite() -> dict:
    with open(SUITE, encoding="utf-8") as fh:
        return json.load(fh)


class ConstantsTest(unittest.TestCase):
    def test_k_quant_rows_are_whole_super_blocks(self) -> None:
        # Every matrix's row length (ne0) is a multiple of 256, so llama-quantize never falls back.
        self.assertEqual(g.HIDDEN % 256, 0)
        self.assertEqual(g.INTERMEDIATE % 256, 0)
        for m in g.MODELS:
            self.assertEqual((m.heads * m.head_dim) % 256, 0, m.name)
            self.assertEqual(m.heads % m.kv_heads, 0, m.name)
            self.assertGreaterEqual(m.layers, 2, m.name)

    def test_models_cover_the_features(self) -> None:
        by = {m.name: m for m in g.MODELS}
        self.assertEqual(by["llama_mha"].heads, by["llama_mha"].kv_heads)
        self.assertLess(by["llama_gqa"].kv_heads, by["llama_gqa"].heads)
        self.assertTrue(by["llama_gqa"].tied)
        self.assertEqual(by["llama_gqa"].rope["rope_type"], "llama3")
        self.assertEqual(by["mistral_swa"].arch, "MistralForCausalLM")
        self.assertIsNotNone(by["mistral_swa"].sliding_window)

    def test_window_is_exercised(self) -> None:
        # Shorter than the longest prompt, and than every prompt plus its generation.
        window = next(m.sliding_window for m in g.MODELS if m.sliding_window)
        lengths = [len(p["ids"]) for p in suite()["prompts"]]
        self.assertLess(window, max(lengths))
        for n in lengths:
            self.assertLess(window, n + g.N_PREDICT)

    def test_names(self) -> None:
        names = [p.name for p in g.PROMPTS] + [m.name for m in g.MODELS] + [f for f, _ in g.GGUF_FORMATS]
        for n in names:
            self.assertRegex(n, r"^[a-z0-9_]+$")
        self.assertEqual(len({p.name for p in g.PROMPTS}), len(g.PROMPTS))
        for fmt, cache in g.TORCH_CASES:
            self.assertIn(fmt, [g.HF_FORMAT] + [f for f, _ in g.GGUF_FORMATS])
            self.assertIn(cache, g.TORCH_TOLERANCES)
        self.assertEqual({g.family(f) for f, _ in g.GGUF_FORMATS}, set(g.LLAMACPP_RULES))

    def test_bootstrap_compiles(self) -> None:
        source = g.convert_bootstrap()
        compile(source, "<convert_bootstrap>", "exec")
        self.assertIn(repr(g.GGUF_PRE), source)
        self.assertIn("get_vocab_base_pre", source)


class TorchEnvironmentTest(unittest.TestCase):
    def test_pin_sets_and_reports_conflicts(self) -> None:
        import fixturelib
        from unittest import mock

        with mock.patch.dict(os.environ, {"MKL_CBWR": "AUTO"}, clear=True):
            conflicts = fixturelib.pin_torch_cpu_environment()
            self.assertEqual(len(conflicts), 1)
            self.assertIn("MKL_CBWR='AUTO'", conflicts[0])
            self.assertEqual(os.environ["ATEN_CPU_CAPABILITY"], "default")
            self.assertEqual(os.environ["MKL_CBWR"], "AUTO")  # never overridden silently
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(fixturelib.pin_torch_cpu_environment(), [])
            self.assertEqual({k: os.environ[k] for k in fixturelib.TORCH_CPU_ENV}, fixturelib.TORCH_CPU_ENV)

    def test_import_leaves_the_environment_alone(self) -> None:
        # Only the program pins the configuration: an import (unit tests, gen_llama32_ref's own
        # import) must not change the numerics of other generators in the same process.
        code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import gen_llm_tiny; "
                "print(any(k in os.environ for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR')))")
        env = {k: v for k, v in os.environ.items() if k not in ("ATEN_CPU_CAPABILITY", "MKL_CBWR")}
        out = subprocess.run([sys.executable, "-c", code, HERE], capture_output=True, text=True, env=env, check=True)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False")

    def test_suite_records_no_machine_dependent_build_fields(self) -> None:
        build = suite()["llama_cpp"]
        self.assertEqual(sorted(build), ["cmake_flags", "commit", "logits_program"])
        self.assertEqual(suite()["torch_config"]["env"], g.fixturelib.TORCH_CPU_ENV)


class CommittedTest(unittest.TestCase):
    """The committed suite sidecar and manifest agree with the generator's constants."""

    def test_suite_matches_constants(self) -> None:
        s = suite()
        self.assertEqual([(p["name"], p["text"]) for p in s["prompts"]], [(p.name, p.text) for p in g.PROMPTS])
        self.assertEqual(s["n_predict"], g.N_PREDICT)
        self.assertEqual(s["torch_tolerances"], g.TORCH_TOLERANCES)
        self.assertEqual(s["llamacpp_rules"], g.LLAMACPP_RULES)
        self.assertEqual(s["models"], [m.name for m in g.MODELS])
        self.assertEqual(s["llama_cpp"]["commit"], g.LLAMA_CPP_COMMIT)
        self.assertEqual(s["llama_cpp"]["cmake_flags"], list(g.CMAKE_FLAGS))
        for p in s["prompts"]:
            self.assertEqual(p["ids"][0], 0)  # BOS

    def test_manifest_has_every_hosted_file(self) -> None:
        with open(g.DEFAULT_MANIFEST, encoding="utf-8") as fh:
            entries = {e["name"]: e for e in json.load(fh)["entries"]}
        for m in g.MODELS:
            with open(os.path.join(g.DEFAULT_OUT, m.name, "model.json"), encoding="utf-8") as fh:
                files = json.load(fh)["files"]
            want = list(g.HF_FILES) + [g.gguf_file(m.name, f) for f, _ in g.GGUF_FORMATS]
            self.assertEqual(sorted(files), sorted(want))
            for name, info in files.items():
                e = entries[g.manifest_name(m.name, name)]
                self.assertEqual((e["sha256"], e["size"]), (info["sha256"], info["size"]), name)
                self.assertEqual(e["path"], g.hosted_path(m.name, name))
                self.assertEqual(e["url"], g.RELEASE_URL + g.hosted_name(m.name, name))

    def test_cases_name_the_hosted_files(self) -> None:
        for m in g.MODELS:
            with open(os.path.join(g.DEFAULT_OUT, m.name, "model.json"), encoding="utf-8") as fh:
                files = json.load(fh)["files"]
            for fmt, cache in g.TORCH_CASES:
                with open(os.path.join(g.DEFAULT_OUT, m.name, f"torch_{fmt}_kv{cache}.json"), encoding="utf-8") as fh:
                    case = json.load(fh)
                name = case["file"].split("/")[-1]
                self.assertEqual(case["file_sha256"], files[name]["sha256"])


@unittest.skipUnless(HAVE_NUMPY, "needs NumPy")
class NumpyTest(unittest.TestCase):
    @staticmethod
    def permute(w, n_head):
        """llama.cpp's LlamaModel.permute (convert_hf_to_gguf), in NumPy."""
        return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

    def test_unpermute_inverts_the_converter(self) -> None:
        rng = np.random.default_rng(0)
        for n_head, head_dim in ((4, 64), (2, 64), (8, 32), (2, 32)):
            w = rng.standard_normal((n_head * head_dim, 16))
            self.assertTrue(np.array_equal(g.unpermute(self.permute(w, n_head), n_head), w))
            self.assertFalse(np.array_equal(self.permute(w, n_head), w))

    def test_robust_tokens(self) -> None:
        self.assertEqual(g.robust_tokens(np.array([1.0, 2.0, 0.5, 3.0]), 0.6), 2)
        self.assertEqual(g.robust_tokens(np.array([1.0, 2.0]), 0.6), 2)
        self.assertEqual(g.robust_tokens(np.array([0.1, 2.0]), 0.6), 0)
        self.assertEqual(g.robust_tokens(np.array([0.6]), 0.6), 1)  # at the threshold passes

    def test_gaps(self) -> None:
        row = np.array([0.0, 3.0, 2.5, -1.0, 2.9, 1.0, 0.5])
        self.assertAlmostEqual(g.top2_gap(row), 0.1)
        self.assertAlmostEqual(g.top_k_margin(row, 2), 0.4)
        self.assertEqual(g.top_k_ids(row, 3), {1, 4, 2})


@unittest.skipUnless(g.IMPORT_ERROR is None, "needs the pinned PyTorch environment")
class TorchTest(unittest.TestCase):
    def test_ntk_by_parts_frequencies(self) -> None:
        torch = g.torch
        spec = next(m for m in g.MODELS if m.name == "llama_gqa")
        rope = spec.rope
        inv = g.inv_freq_f64(spec.head_dim, rope["rope_theta"], rope, None)
        base = 1.0 / rope["rope_theta"] ** (torch.arange(0, spec.head_dim, 2, dtype=torch.float64) / spec.head_dim)
        wl = 2 * torch.pi / base
        orig = rope["original_max_position_embeddings"]
        high = wl < orig / rope["high_freq_factor"]
        low = wl > orig / rope["low_freq_factor"]
        # All three bands of graph-ir.md §3.4.1 are non-empty.
        self.assertEqual((int(high.sum()), int((~high & ~low).sum()), int(low.sum())), (3, 3, 26))
        self.assertTrue(torch.equal(inv[high], base[high]))
        self.assertTrue(torch.allclose(inv[low], base[low] / rope["factor"], rtol=0, atol=0))
        # transformers' own (f32) computation agrees to f32 precision.
        cfg = g.hf_config(spec)
        ref, _ = g.transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS["llama3"](cfg, "cpu")
        self.assertTrue(torch.allclose(inv, ref.to(torch.float64), rtol=1e-6, atol=0))

    def test_rotary_matches_transformers(self) -> None:
        torch = g.torch
        spec = next(m for m in g.MODELS if m.name == "llama_mha")
        cfg = g.hf_config(spec)
        ours = g.F64Rotary(g.inv_freq_f64(spec.head_dim, spec.rope["rope_theta"], spec.rope, None))
        theirs = g.transformers.models.llama.modeling_llama.LlamaRotaryEmbedding(cfg)
        x = torch.zeros(1, 1, 8, dtype=torch.float64)
        pos = torch.arange(80)[None]
        for a, b in zip(ours(x, pos), theirs(x, pos)):
            self.assertLess(float((a - b).abs().max()), 1e-5)  # transformers' f32 angles at positions < 80

    def test_f16_cache_rounds_keys_and_values(self) -> None:
        torch = g.torch
        import transformers.models.llama.modeling_llama as ml

        seen = {}
        original = ml.eager_attention_forward

        def spy(module, query, key, value, *args, **kwargs):
            seen["k"], seen["v"] = key, value
            return original(module, query, key, value, *args, **kwargs)

        ml.eager_attention_forward = spy
        try:
            with g.F16Cache():
                q = torch.randn(1, 2, 3, 4, dtype=torch.float64)
                module = type("M", (), {"num_key_value_groups": 1, "training": False})()
                ml.eager_attention_forward(module, q, q.clone(), q.clone(), None, scaling=0.5)
        finally:
            ml.eager_attention_forward = original
        for t in seen.values():
            self.assertTrue(torch.equal(t, t.to(torch.float16).to(torch.float64)))
        self.assertIs(ml.eager_attention_forward, original)


if __name__ == "__main__":
    unittest.main()
