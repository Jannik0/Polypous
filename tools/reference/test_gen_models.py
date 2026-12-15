#!/usr/bin/env python3
"""Tests for gen_models.py: `--check` on the committed model fixtures and the graph export.

Run with: python -m unittest discover -s tools/reference -v

These run the real generator and need the pinned PyTorch environment (requirements.txt); they are
skipped without it. The standard-library checks of the model fixtures are in
tools/ci/test_check_fixtures.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402

try:
    import gen_models  # noqa: E402
    import safetensors.torch

    HAVE_TORCH = gen_models.IMPORT_ERROR is None and not gen_models.gen_ops.version_problems()
except Exception:  # pragma: no cover - environment dependent
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class GeneratorCheckTest(unittest.TestCase):
    """End to end: --check on a copy of the committed model fixtures, then broken copies."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.out = os.path.join(self.tmp, "models")
        shutil.copytree(gen_models.DEFAULT_OUT, self.out)

    def check(self) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = gen_models.main(["--check", "--out", self.out])
        return code, err.getvalue()

    def test_committed_fixtures_pass(self) -> None:
        self.assertEqual(self.check(), (0, ""))

    def test_detects_a_changed_weight(self) -> None:
        path = os.path.join(self.out, "mlp", "model.safetensors")
        with open(path, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed: mlp/model.safetensors", err)

    def test_detects_missing_and_extra(self) -> None:
        os.remove(os.path.join(self.out, "cnn", "batch4_bf16.json"))
        with open(os.path.join(self.out, "cnn", "batch9_f32.json"), "w") as f:
            f.write("{}\n")
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("missing: cnn/batch4_bf16.json", err)
        self.assertIn("extra: cnn/batch9_f32.json", err)

    def test_regenerating_removes_stale_cases(self) -> None:
        with open(os.path.join(self.out, "cnn", "batch9_f32.json"), "w") as f:
            f.write("{}\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gen_models.main(["--out", self.out]), 0)
        self.assertEqual(fixturelib.compare_trees(self.out, gen_models.DEFAULT_OUT), [])


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class GraphExportTest(unittest.TestCase):
    def graph(self, name: str) -> dict:
        with open(os.path.join(gen_models.DEFAULT_OUT, name, "model.graph.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_params_are_the_state_dict_keys(self) -> None:
        for name, spec in gen_models.MODELS.items():
            model, _ = gen_models.build_model(spec)
            keys = [k for k in model.state_dict() if not k.endswith("num_batches_tracked")]
            # Same names; the graph lists each node's params in catalog order (batch_norm: running
            # statistics first), the state_dict in module order.
            self.assertEqual(sorted(p["name"] for p in self.graph(name)["params"]), sorted(keys))
            # PyTorch loads the weights unchanged (the counter is the only key left out).
            state = safetensors.torch.load_file(os.path.join(gen_models.DEFAULT_OUT, name, "model.safetensors"))
            missing, unexpected = model.load_state_dict(state, strict=False)
            self.assertEqual(unexpected, [])
            self.assertTrue(all(k.endswith("num_batches_tracked") for k in missing), missing)

    def test_cnn_nodes_follow_the_modules(self) -> None:
        nodes = self.graph("cnn")["nodes"]
        self.assertEqual(
            [(n["id"], n["op"]) for n in nodes],
            [("conv1", "nn.conv2d"), ("relu1", "nn.relu"), ("pool1", "nn.max_pool2d"), ("conv2", "nn.conv2d"),
             ("bn", "nn.batch_norm"), ("relu2", "nn.relu"), ("pool2", "nn.adaptive_avg_pool2d"),
             ("flatten", "core.flatten"), ("fc", "nn.linear")],
        )
        self.assertEqual(nodes[3]["params"], {"weight": "conv2.weight"})  # no bias
        self.assertEqual(nodes[2]["attrs"]["stride"], [2, 2])
        self.assertEqual(nodes[6]["attrs"], {"output_size": [3, 3]})

    def test_batch_norm_statistics_are_not_defaults(self) -> None:
        model, _ = gen_models.build_model(gen_models.MODELS["cnn"])
        bn = model.bn
        self.assertFalse(bool((bn.running_mean == 0).all()))
        self.assertFalse(bool((bn.running_var == 1).all()))
        self.assertFalse(bool((bn.weight == 1).all()))
        self.assertFalse(bool((bn.bias == 0).all()))

    def test_unsupported_module_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            gen_models.layer_node("x", gen_models.nn.Tanh(), "image")


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class DecoderLayerTest(unittest.TestCase):
    """The session model `decoder_layer` (testing-strategy.md §3.5, schema version 3)."""

    def test_reference_matches_transformers(self) -> None:
        """The generator's f64 layer, run as a session with an f64 cache, equals transformers'
        own `LlamaDecoderLayer` on the whole sequence at once (eager attention, causal mask),
        within the difference of transformers' f32 RoPE angles."""
        import torch
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

        d = gen_models.DECODER
        cfg = LlamaConfig(
            hidden_size=d["hidden"], intermediate_size=d["intermediate"], num_attention_heads=d["heads"],
            num_key_value_heads=d["kv_heads"], head_dim=d["head_dim"], rms_norm_eps=d["eps"],
            rope_theta=d["theta"], max_position_embeddings=64, attention_bias=False, mlp_bias=False,
        )
        cfg._attn_implementation = "eager"
        layer = LlamaDecoderLayer(cfg, 0).double().eval()
        w = gen_models.decoder_weights()
        names = {
            "attn_norm.weight": layer.input_layernorm.weight, "ffn_norm.weight": layer.post_attention_layernorm.weight,
            "q_proj.weight": layer.self_attn.q_proj.weight, "k_proj.weight": layer.self_attn.k_proj.weight,
            "v_proj.weight": layer.self_attn.v_proj.weight, "o_proj.weight": layer.self_attn.o_proj.weight,
            "gate_proj.weight": layer.mlp.gate_proj.weight, "up_proj.weight": layer.mlp.up_proj.weight,
            "down_proj.weight": layer.mlp.down_proj.weight,
        }
        with torch.no_grad():
            for name, param in names.items():
                param.copy_(w[name].double())
            gen = torch.Generator().manual_seed(1)
            xs = [torch.rand(d["batch"], seq, d["hidden"], generator=gen, dtype=torch.float64) * 2 - 1
                  for _, seq in gen_models.SESSION_STEPS]
            ours = torch.cat(gen_models.run_session(w, xs, torch.float64, torch.float64), dim=1)
            x = torch.cat(xs, dim=1)
            n = x.shape[1]
            pos = torch.arange(n)[None]
            cos, sin = LlamaRotaryEmbedding(cfg).double()(x, pos)
            mask = torch.full((n, n), float("-inf"), dtype=torch.float64).triu(1)[None, None]
            out = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
            theirs = out[0] if isinstance(out, tuple) else out
        self.assertLess((ours - theirs).abs().max().item(), 1e-5)

    def test_graphs_differ_only_in_the_cache_dtype(self) -> None:
        f32, f16 = gen_models.decoder_graph("f32"), gen_models.decoder_graph("f16")
        self.assertEqual({e["dtype"] for e in f32["state"]}, {"float"})
        self.assertEqual({e["dtype"] for e in f16["state"]}, {"f16"})
        strip = lambda g: {k: v for k, v in g.items() if k != "state"}  # noqa: E731
        self.assertEqual(strip(f32), strip(f16))

    def test_the_f16_cache_rounds_at_the_write(self) -> None:
        """The f16 reference differs from the f32 one only through the cache's rounding."""
        import torch

        w = gen_models.decoder_weights()
        d = gen_models.DECODER
        gen = torch.Generator().manual_seed(2)
        xs = [torch.rand(d["batch"], seq, d["hidden"], generator=gen) for _, seq in gen_models.SESSION_STEPS]
        with torch.no_grad():
            a = gen_models.run_session(w, xs, torch.float64, torch.float16)
            b = gen_models.run_session(w, xs, torch.float64, torch.float64)
        diff = max((x - y).abs().max().item() for x, y in zip(a, b))
        self.assertGreater(diff, 1e-6)
        self.assertLess(diff, gen_models.SESSION_TOLERANCES["f16"]["atol"])


if __name__ == "__main__":
    unittest.main()
