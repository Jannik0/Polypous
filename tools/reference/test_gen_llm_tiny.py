#!/usr/bin/env python3
"""Tests for gen_llm_tiny.py (docs/testing-strategy.md §3.13).

Run with: python -m unittest discover -s tools/reference -v
The constant and consistency checks need only the standard library (CI runs them); the numeric ones
skip without NumPy or PyTorch.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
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


def prompt_ids(model: str) -> dict[str, list[int]]:
    """The prompts' ids for a model (its tokenizer's), as tiny.json records them."""
    s = suite()
    for t in s["tokenizers"].values():
        if model in t["models"]:
            return t["prompt_ids"]
    return {p["name"]: p["ids"] for p in s["prompts"]}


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
        # Shorter than the longest prompt, and than every prompt plus its generation; Gemma 2's
        # (v2) shorter than every prompt.
        for m in g.MODELS:
            if not m.sliding_window:
                continue
            lengths = [len(ids) for ids in prompt_ids(m.name).values()]
            self.assertLess(m.sliding_window, max(lengths), m.name)
            for n in lengths:
                self.assertLess(m.sliding_window, n + g.N_PREDICT, m.name)
            if m.release != g.RELEASE:
                self.assertLess(m.sliding_window, min(lengths), m.name)

    def test_v2_models_cover_d4(self) -> None:
        # #152-#154 D4: what each family's tiny model must exercise.
        by = {m.name: m for m in g.MODELS}
        qwen, phi, gemma = by["qwen2_gqa"], by["phi3_fused"], by["gemma2_swa"]
        self.assertEqual(qwen.arch, "Qwen2ForCausalLM")
        self.assertLess(qwen.kv_heads, qwen.heads)
        self.assertTrue(qwen.tied)
        self.assertGreater(qwen.bias_std, 0)
        self.assertEqual(phi.arch, "Phi3ForCausalLM")  # fused qkv_proj and gate_up_proj
        rot = int(phi.head_dim * phi.rope["partial_rotary_factor"])
        self.assertLess(rot, phi.head_dim)
        self.assertEqual(rot, int(phi.rope["partial_rotary_factor"] * g.HIDDEN) // phi.heads)  # llama.cpp's converter
        self.assertEqual(rot % 2, 0)
        self.assertEqual(phi.heads * phi.head_dim, g.HIDDEN)
        self.assertEqual(g.PHI3_VARIANTS, ("longrope", "su"))
        self.assertEqual(gemma.arch, "Gemma2ForCausalLM")
        self.assertGreaterEqual(gemma.layers, 4)  # the sliding/full pair repeats
        self.assertEqual(gemma.layers % 2, 0)
        self.assertNotEqual(gemma.query_pre_attn_scalar, gemma.head_dim)
        self.assertNotEqual(gemma.query_pre_attn_scalar, g.HIDDEN // gemma.heads)
        self.assertIsNotNone(gemma.attn_softcap)
        self.assertIsNotNone(gemma.final_softcap)
        self.assertTrue(gemma.norm_offset and gemma.tied and gemma.gguf_window)
        self.assertEqual(math.isqrt(g.HIDDEN) ** 2, g.HIDDEN)  # the embedding scale sqrt(hidden) is exact
        for m in (qwen, phi, gemma):
            self.assertEqual(m.release, "fixtures-llm-tiny-v2")
        for m in g.MODELS:
            self.assertIn(m.release, g.RELEASES)
            self.assertIn(m.tokenizer, g.TOKENIZER_BOS)

    def test_gemma2_attention_scalar_follows_llama_cpp(self) -> None:
        self.assertEqual(g.gemma2_attention_scalar(26, 2304, 8, 256), 256)  # 2B: head_dim
        self.assertEqual(g.gemma2_attention_scalar(42, 3584, 16, 256), 256)  # 9B
        self.assertEqual(g.gemma2_attention_scalar(46, 4608, 32, 128), 144)  # 27B: hidden / heads
        gemma = next(m for m in g.MODELS if m.name == "gemma2_swa")
        self.assertEqual(g.gemma2_attention_scalar(gemma.layers, g.HIDDEN, gemma.heads, gemma.head_dim), gemma.head_dim)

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
        for pre in (g.GGUF_PRE, g.QWEN2_PRE):
            source = g.convert_bootstrap(pre)
            compile(source, "<convert_bootstrap>", "exec")
            self.assertIn(repr(pre), source)
            self.assertIn("get_vocab_base_pre", source)
        self.assertEqual(g.convert_bootstrap(), g.convert_bootstrap(g.GGUF_PRE))

    def test_spm_options(self) -> None:
        # One SentencePiece model per family: their special ids and dummy prefixes differ.
        gemma, phi = g.SPM_OPTIONS["gemma2"], g.SPM_OPTIONS["phi3"]
        self.assertEqual((gemma["pad_id"], gemma["eos_id"], gemma["bos_id"], gemma["unk_id"]), (0, 1, 2, 3))
        self.assertEqual((phi["unk_id"], phi["bos_id"], phi["eos_id"]), (0, 1, 2))
        self.assertFalse(gemma["add_dummy_prefix"])
        self.assertTrue(phi["add_dummy_prefix"])
        self.assertEqual(g.SPM_COMMON["num_threads"], 1)  # deterministic training
        self.assertEqual(len(g.PHI3_ADDED), 11)


class LibmPolicyTest(unittest.TestCase):
    """The llama.cpp cases that depend on the C library (owner decision on PR 245): written and
    compared only on the reference C library."""

    SMALL = {
        "gemma2_swa/llamacpp_f16.json": b"new-json", "gemma2_swa/llamacpp_f16.safetensors": b"new-st",
        "gemma2_swa/torch_hf_kvf32.json": b"torch", "qwen2_gqa/llamacpp_f16.json": b"qwen", "tiny.json": b"suite",
    }

    def test_dependence_is_a_property_of_the_graph(self) -> None:
        by = {m.name: m for m in g.MODELS}
        self.assertEqual([m.name for m in g.MODELS if g.libm_dependent(m)], ["gemma2_swa"])
        import dataclasses
        self.assertTrue(g.libm_dependent(dataclasses.replace(by["llama_mha"], final_softcap=30.0)))
        self.assertTrue(g.libm_dependent(dataclasses.replace(by["qwen2_gqa"], activation="gelu_pytorch_tanh")))
        self.assertFalse(g.libm_dependent(dataclasses.replace(by["gemma2_swa"], attn_softcap=None, final_softcap=None,
                                                              activation="silu")))
        self.assertEqual(suite()["llamacpp_libm"], g.libm_record())

    def test_held_files(self) -> None:
        self.assertEqual(g.held_files(self.SMALL, g.LLAMACPP_REFERENCE_LIBC), [])
        self.assertEqual(g.held_files(self.SMALL, "glibc 2.39"),
                         ["gemma2_swa/llamacpp_f16.json", "gemma2_swa/llamacpp_f16.safetensors"])

    def test_keep_committed(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            os.makedirs(os.path.join(out, "gemma2_swa"))
            with open(os.path.join(out, "gemma2_swa", "llamacpp_f16.json"), "wb") as fh:
                fh.write(b"committed")
            held = g.held_files(self.SMALL, "glibc 2.39")
            kept = g.keep_committed(out, self.SMALL, held)
            self.assertEqual(kept["gemma2_swa/llamacpp_f16.json"], b"committed")
            self.assertNotIn("gemma2_swa/llamacpp_f16.safetensors", kept)  # none committed: not written
            self.assertEqual(kept["qwen2_gqa/llamacpp_f16.json"], b"qwen")
            self.assertEqual(g.keep_committed(out, self.SMALL, []), self.SMALL)

    def run_main(self, out: str, libc: str, *flags: str) -> tuple[int, str]:
        """main() on a fake generation (SMALL, no hosted files) with this machine's C library `libc`."""
        import contextlib
        import io
        from unittest import mock

        result = g.Output(hosted={}, small=dict(self.SMALL), report=[])
        err = io.StringIO()
        with mock.patch.multiple(g, IMPORT_ERROR=None, version_problems=lambda: [], reproducibility_problems=lambda: [],
                                 generate=lambda *a, **k: result, this_libc=lambda: libc, update_manifest=lambda *a: None,
                                 compare_hosted=lambda h: []), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            code = g.main(["--llama-cpp", out, "--out", out, "--cache", out, *flags])
        return code, err.getvalue()

    def committed(self, out: str) -> None:
        for rel, data in self.SMALL.items():
            os.makedirs(os.path.dirname(os.path.join(out, rel)) or out, exist_ok=True)
            with open(os.path.join(out, rel), "wb") as fh:
                fh.write(b"committed" if rel.startswith("gemma2_swa/llamacpp_") else data)

    def read(self, out: str, rel: str) -> bytes:
        with open(os.path.join(out, rel), "rb") as fh:
            return fh.read()

    def test_plain_run_keeps_the_reference_files_elsewhere(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            self.committed(out)
            code, err = self.run_main(out, "glibc 2.39")
            self.assertEqual(code, 0)
            self.assertEqual(self.read(out, "gemma2_swa/llamacpp_f16.json"), b"committed")
            self.assertEqual(self.read(out, "qwen2_gqa/llamacpp_f16.json"), b"qwen")
            self.assertIn("machine-dependent (reference glibc 2.41, this machine glibc 2.39): left as committed", err)

    def test_plain_run_writes_everything_on_the_reference(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            self.committed(out)
            self.assertEqual(self.run_main(out, g.LLAMACPP_REFERENCE_LIBC)[0], 0)
            self.assertEqual(self.read(out, "gemma2_swa/llamacpp_f16.json"), b"new-json")

    def test_check_skips_the_reference_files_elsewhere(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            self.committed(out)
            code, err = self.run_main(out, "glibc 2.39", "--check")
            self.assertEqual(code, 0, err)
            self.assertIn("machine-dependent (reference glibc 2.41, this machine glibc 2.39): not compared", err)

    def test_check_compares_everything_on_the_reference(self) -> None:
        with tempfile.TemporaryDirectory() as out:
            self.committed(out)
            code, err = self.run_main(out, g.LLAMACPP_REFERENCE_LIBC, "--check")
            self.assertEqual(code, 1)
            self.assertIn("llamacpp_f16.json", err)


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
        # Every model not on the suite tokenizer is in exactly one entry of `tokenizers`.
        listed = [m for t in s["tokenizers"].values() for m in t["models"]]
        self.assertEqual(sorted(listed), sorted(m.name for m in g.MODELS if m.tokenizer != "suite"))
        for name, t in s["tokenizers"].items():
            self.assertEqual(t["models"], [m.name for m in g.MODELS if m.tokenizer == name])
            self.assertEqual(list(t["prompt_ids"]), [p.name for p in g.PROMPTS])
            for ids in t["prompt_ids"].values():
                self.assertEqual(ids[0] == t["special_tokens"].get(t["bos"]), t["add_bos"], name)

    def test_v1_entries_unchanged(self) -> None:
        # The v2 models (#152-#154) leave the v1 suite as it was: its models first, the suite
        # tokenizer and prompts, and the v1 release's manifest entries before any v2 entry.
        s = suite()
        self.assertEqual(s["models"][:3], ["llama_mha", "llama_gqa", "mistral_swa"])
        self.assertEqual(s["tokenizer"]["gguf_pre"], g.GGUF_PRE)
        with open(g.DEFAULT_MANIFEST, encoding="utf-8") as fh:
            tiny = [e for e in json.load(fh)["entries"] if e["name"].startswith("llm-tiny-")]
        releases = [e["url"].split("/releases/download/")[1].split("/")[0] for e in tiny]
        self.assertEqual(releases, sorted(releases, key=g.RELEASES.index))
        self.assertEqual(sum(r == g.RELEASE for r in releases), 27)

    def test_manifest_has_every_hosted_file(self) -> None:
        with open(g.DEFAULT_MANIFEST, encoding="utf-8") as fh:
            entries = {e["name"]: e for e in json.load(fh)["entries"]}
        for m in g.MODELS:
            with open(os.path.join(g.DEFAULT_OUT, m.name, "model.json"), encoding="utf-8") as fh:
                files = json.load(fh)["files"]
            want = list(g.hf_file_names(m)) + [g.gguf_file(m.name, f) for f, _ in g.GGUF_FORMATS]
            self.assertEqual(sorted(files), sorted(want))
            for name, info in files.items():
                e = entries[g.manifest_name(m.name, name)]
                self.assertEqual((e["sha256"], e["size"]), (info["sha256"], info["size"]), name)
                self.assertEqual(e["path"], g.hosted_path(m.name, name))
                self.assertEqual(e["url"], g.release_url(m.release) + g.hosted_name(m.name, name))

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

    def test_partial_rotary_matches_transformers(self) -> None:
        torch = g.torch
        spec = next(m for m in g.MODELS if m.name == "phi3_fused")
        cfg = g.hf_config(spec)
        dim = g.rotary_dim(cfg)
        self.assertEqual(dim, 48)
        ours = g.F64Rotary(g.inv_freq_f64(dim, spec.rope["rope_theta"], spec.rope, None))
        theirs = g.transformers.models.phi3.modeling_phi3.Phi3RotaryEmbedding(cfg)
        x = torch.zeros(1, 1, 8, dtype=torch.float64)
        pos = torch.arange(80)[None]
        for a, b in zip(ours(x, pos), theirs(x, pos)):
            self.assertEqual(a.shape[-1], dim)
            self.assertLess(float((a - b).abs().max()), 1e-5)

    def test_phi3_variants_read_as_longrope(self) -> None:
        spec = next(m for m in g.MODELS if m.name == "phi3_fused")
        for variant in g.PHI3_VARIANTS:
            config = g.phi3_variant(spec, variant)  # raises unless transformers reads it as longrope
            self.assertEqual(config["architectures"], ["Phi3ForCausalLM"])
        self.assertEqual(g.phi3_variant(spec, "su")["rope_scaling"]["type"], "su")

    def test_gemma2_norm_offsets_are_exact(self) -> None:
        np = g.np
        spec = next(m for m in g.MODELS if m.name == "gemma2_swa")
        weights = g.init_weights(spec)
        norms = [n for n in weights if n.endswith("norm.weight")]
        self.assertEqual(len(norms), 4 * spec.layers + 1)  # four per layer, the post-norms included, and the final one
        for name in norms:
            w = weights[name].astype(np.float64)
            scale = w + 1
            self.assertTrue(np.array_equal(scale.astype(np.float16).astype(np.float64), scale), name)
            low, high = spec.final_norm_range if name == "model.norm.weight" else g.NORM_RANGE
            self.assertTrue(low <= scale.min() and scale.max() <= high, name)
            self.assertGreater(np.abs(w).max(), 0.1, name)  # random offsets, not zeros

    def test_qwen2_biases_and_phi3_fused_gains(self) -> None:
        np = g.np
        qwen = g.init_weights(next(m for m in g.MODELS if m.name == "qwen2_gqa"))
        for part in ("q", "k", "v"):
            self.assertGreater(np.abs(qwen[f"model.layers.0.self_attn.{part}_proj.bias"]).max(), 0.1)
        self.assertNotIn("model.layers.0.self_attn.o_proj.bias", qwen)
        spec = next(m for m in g.MODELS if m.name == "phi3_fused")
        qkv = g.init_weights(spec)["model.layers.0.self_attn.qkv_proj.weight"].astype(np.float64)
        q, k, v = np.split(qkv, np.cumsum(g.fused_rows(spec, "qkv_proj"))[:-1])
        self.assertEqual((q.shape[0], k.shape[0], v.shape[0]), (256, 128, 128))
        self.assertAlmostEqual(v.std() / q.std(), g.GAINS["v_proj"] / g.GAINS["q_proj"], delta=0.1)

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
