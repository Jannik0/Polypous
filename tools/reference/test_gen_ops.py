#!/usr/bin/env python3
"""Tests for the `--check` comparison of gen_ops.py.

Run with: python -m unittest discover -s tools/reference -v

`CompareTreesTest` uses the standard library only and runs in CI. `GeneratorCheckTest` runs the real
generator and needs the pinned PyTorch environment (requirements.txt); it is skipped without it.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402


def write(root: str, rel: str, data: bytes) -> None:
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class CompareTreesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.committed = tempfile.mkdtemp()
        self.generated = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.committed)
        self.addCleanup(shutil.rmtree, self.generated)
        for root in (self.committed, self.generated):
            write(root, "core.add/a.json", b"{}\n")
            write(root, "core.add/a.safetensors", b"\x00\x01")

    def test_identical(self) -> None:
        self.assertEqual(fixturelib.compare_trees(self.committed, self.generated), [])

    def test_changed(self) -> None:
        write(self.committed, "core.add/a.safetensors", b"\x00\x02")
        self.assertEqual(
            fixturelib.compare_trees(self.committed, self.generated),
            ["changed: core.add/a.safetensors (differs from the generator's output)"],
        )

    def test_missing(self) -> None:
        write(self.generated, "core.cast/b.json", b"{}\n")
        self.assertEqual(
            fixturelib.compare_trees(self.committed, self.generated),
            ["missing: core.cast/b.json (generated, not committed)"],
        )

    def test_extra(self) -> None:
        write(self.committed, "core.add/old.json", b"{}\n")
        self.assertEqual(
            fixturelib.compare_trees(self.committed, self.generated),
            ["extra: core.add/old.json (committed, no case generates it)"],
        )

    def test_missing_committed_directory(self) -> None:
        problems = fixturelib.compare_trees(os.path.join(self.committed, "nope"), self.generated)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all(p.startswith("missing: ") for p in problems))


OPS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "fixtures", "small", "ops")


class SchemaVersionTest(unittest.TestCase):
    """Committed op sidecars: the transformer ops and the model-scale matmul cases use schema 3
    (testing-strategy.md §3.11), every other case keeps schema 1."""

    def test_versions(self) -> None:
        seen = {1: 0, 3: 0}
        for rel in fixturelib.list_files(OPS):
            if not rel.endswith(".json"):
                continue
            with open(os.path.join(OPS, rel), encoding="utf-8") as f:
                version = json.load(f)["schema_version"]
            op, case = rel.split("/")
            want = 3 if op.startswith("transformer.") or case.startswith("model_scale_") else 1
            self.assertEqual(version, want, rel)
            seen[version] += 1
        self.assertGreater(seen[3], 0)


try:
    import gen_ops  # noqa: E402

    HAVE_TORCH = gen_ops.IMPORT_ERROR is None and not gen_ops.version_problems()
except Exception:  # pragma: no cover - environment dependent
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class GeneratorCheckTest(unittest.TestCase):
    """End to end: --check on a copy of the committed fixtures, then broken copies."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.out = os.path.join(self.tmp, "ops")
        shutil.copytree(gen_ops.DEFAULT_OUT, self.out)

    def check(self) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = gen_ops.main(["--check", "--out", self.out])
        return code, err.getvalue()

    def test_committed_fixtures_pass(self) -> None:
        self.assertEqual(self.check(), (0, ""))

    def test_detects_changed(self) -> None:
        path = os.path.join(self.out, "core.add", "same_shape_f32.safetensors")
        with open(path, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([last[0] ^ 1]))
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed: core.add/same_shape_f32.safetensors", err)

    def test_detects_missing(self) -> None:
        os.remove(os.path.join(self.out, "core.cast", "f32_to_bf16.json"))
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("missing: core.cast/f32_to_bf16.json", err)

    def test_detects_extra(self) -> None:
        write(self.out, "core.add/no_such_case.json", b"{}\n")
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("extra: core.add/no_such_case.json", err)

    def test_regenerating_removes_stale_cases(self) -> None:
        write(self.out, "core.add/no_such_case.json", b"{}\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gen_ops.main(["--out", self.out]), 0)
        self.assertEqual(self.check(), (0, ""))
        self.assertEqual(fixturelib.compare_trees(self.out, gen_ops.DEFAULT_OUT), [])


    def test_detects_changed_schema3_case(self) -> None:
        path = os.path.join(self.out, "transformer.attention", "cache_decode_f32.json")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace('"rtol": 0.001', '"rtol": 0.002', 1))
        code, err = self.check()
        self.assertEqual(code, 1)
        self.assertIn("changed: transformer.attention/cache_decode_f32.json", err)


# A negative quiet NaN and a positive NaN with a payload, as bit patterns, and the canonical NaN
# gen_ops.py writes for expected outputs (testing-strategy.md §3.2, #254), per dtype.
ODD_NANS = {"f32": ("int32", [-0x400000, 0x7FC00001], 0x7FC00000),
            "f16": ("int16", [-0x200, 0x7E01], 0x7E00),
            "bf16": ("int16", [-0x40, 0x7FC1], 0x7FC0)}


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class CanonicalNanTest(unittest.TestCase):
    """Expected outputs hold only the canonical quiet NaN of their dtype; inputs keep their NaN bits."""

    def odd(self, dtype: str) -> object:
        torch = gen_ops.torch
        int_name, bits, _ = ODD_NANS[dtype]
        return torch.tensor(bits + [0x3F80 if dtype == "bf16" else 0x3C00 if dtype == "f16" else 0x3F800000],
                            dtype=getattr(torch, int_name)).view(gen_ops.torch_dtype(dtype))

    def nan_bits(self, t: object, dtype: str) -> list[int]:
        int_name = ODD_NANS[dtype][0]
        return t.view(getattr(gen_ops.torch, int_name))[t.isnan()].tolist()

    def written(self, out: str, op: str, name: str) -> dict[str, object]:
        return gen_ops.safetensors.torch.load_file(os.path.join(out, op, name + ".safetensors"))

    def test_canonical_nans(self) -> None:
        for dtype, (_, bits, canon) in ODD_NANS.items():
            t = gen_ops.canonical_nans(self.odd(dtype))
            self.assertEqual(self.nan_bits(t, dtype), [canon] * len(bits), dtype)
            self.assertEqual(t[-1].item(), 1.0, dtype)
        ints = gen_ops.torch.tensor([1, -2])
        self.assertIs(gen_ops.canonical_nans(ints), ints)

    def test_written_outputs_canonical_inputs_kept(self) -> None:
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        for dtype, (_, bits, canon) in ODD_NANS.items():
            case = gen_ops.Case(
                op="core.neg", name="odd_" + dtype, description="", seed=0, attributes={},
                inputs=lambda rng, d=dtype: [("x", self.odd(d))],
                reference=lambda xs: [("out", xs[0].clone())],
                reference_text="", tolerance=gen_ops.EXACT)
            gen_ops.write_case(case, tmp, {})
            t = self.written(tmp, "core.neg", case.name)
            self.assertEqual(self.nan_bits(t["x"], dtype), bits, dtype)
            self.assertEqual(self.nan_bits(t["out"], dtype), [canon] * len(bits), dtype)
            case3 = gen_ops.Case3(
                op="transformer.rope", name="odd_" + dtype, description="", seed=0, attributes={},
                build=lambda rng, d=dtype: gen_ops.Built([("x", self.odd(d))], [("out", self.odd(d))], []),
                reference_text="", tolerance=gen_ops.EXACT)
            gen_ops.write_case3(case3, tmp, {})
            t = self.written(tmp, "transformer.rope", case3.name)
            self.assertEqual(self.nan_bits(t["x"], dtype), bits, dtype)
            self.assertEqual(self.nan_bits(t["out"], dtype), [canon] * len(bits), dtype)

    def test_committed_outputs_hold_canonical_nans(self) -> None:
        for rel in fixturelib.list_files(OPS):
            if not rel.endswith(".json"):
                continue
            with open(os.path.join(OPS, rel), encoding="utf-8") as f:
                sidecar = json.load(f)
            tensors = self.written(OPS, *rel[: -len(".json")].split("/"))
            for name, t in tensors.items():
                dtype = gen_ops.dtype_name(t)
                if dtype in ODD_NANS and name not in {e["name"] for e in sidecar["inputs"] + sidecar.get("params", [])}:
                    self.assertEqual(set(self.nan_bits(t, dtype)) - {ODD_NANS[dtype][2]}, set(), f"{rel}: {name}")


@unittest.skipUnless(HAVE_TORCH, "needs the pinned PyTorch environment from tools/reference/requirements.txt")
class TransformerReferenceTest(unittest.TestCase):
    """The generator's reference functions against properties graph-ir.md §3.4 states."""

    def setUp(self) -> None:
        self.torch = gen_ops.torch
        self.rng = gen_ops.np.random.Generator(gen_ops.np.random.PCG64(1))

    def test_interleaved_is_rotate_half_on_reordered_features(self) -> None:
        torch = self.torch
        x = gen_ops.normal(self.rng, [2, 3, 4, 8], "f32")
        pos = torch.tensor([[0, 5, 17, 4095]])
        order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
        inter, _ = gen_ops.rope_reference(x, pos, "interleaved", 10000.0)
        rotate_half, _ = gen_ops.rope_reference(x[..., order], pos, "rotate_half", 10000.0)
        self.assertTrue(torch.equal(inter[..., order], rotate_half))

    def test_rope_rotate_half_matches_transformers(self) -> None:
        # transformers' apply_rotary_pos_emb with partial rotary, in f64 with the f32 table.
        torch = self.torch
        x = gen_ops.normal(self.rng, [1, 2, 3, 10], "f32")
        pos = torch.tensor([[0, 1, 300]])
        r = 6
        out, _ = gen_ops.rope_reference(x, pos, "rotate_half", 10000.0, r)
        cos, sin = gen_ops.rope_table(pos, gen_ops.rope_omega(r, 10000.0))
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        xr = x.double()[..., :r]
        rotated = torch.cat([-xr[..., r // 2:], xr[..., : r // 2]], -1)
        want = torch.cat([xr * cos + rotated * sin, x.double()[..., r:]], -1).float()
        self.assertTrue(torch.equal(out, want))

    def test_llama31_bands(self) -> None:
        self.assertEqual(gen_ops.ntk_by_parts_bands(128, 500000.0, 1.0, 4.0, 8192), (29, 6, 29))

    def test_converter_factors(self) -> None:
        ff = gen_ops.llama31_converter_factors()
        self.assertEqual(ff.dtype, self.torch.float32)
        self.assertEqual(ff[:29].tolist(), [1.0] * 29)
        self.assertEqual(ff[35:].tolist(), [8.0] * 29)
        self.assertTrue(all(1.0 < f < 8.0 for f in ff[29:35].tolist()))
        omega = gen_ops.rope_omega(128, 500000.0, freq_factors=ff)
        nbp = gen_ops.rope_omega(128, 500000.0, **gen_ops.LLAMA31)
        self.assertLess(float(((omega / nbp) - 1).abs().max()), 2.0**-22)

    def test_attention_matches_sdpa_in_f64(self) -> None:
        torch, F = self.torch, gen_ops.F
        q = gen_ops.normal(self.rng, [1, 6, 5, 8], "f32")
        k = gen_ops.normal(self.rng, [1, 2, 5, 8], "f32")
        v = gen_ops.normal(self.rng, [1, 2, 5, 4], "f32")
        for mask, window in (("none", None), ("causal", None), ("sliding", 2)):
            ref = gen_ops.attention_reference(q.double(), k.double(), v.double(), mask, window)
            want = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=ref["allowed"], enable_gqa=True)
            self.assertLess(float((ref["out"] - want).abs().max()), 1e-12, mask)

    def test_sliding_window_counts_keys(self) -> None:
        q = gen_ops.normal(self.rng, [1, 1, 6, 4], "f32")
        k = gen_ops.normal(self.rng, [1, 1, 6, 4], "f32")
        ref = gen_ops.attention_reference(q, k, k, "sliding", 3)
        self.assertEqual(ref["allowed"].sum(-1).tolist(), [1, 2, 3, 3, 3, 3])
        self.assertEqual(ref["allowed"][5].tolist(), [False, False, False, True, True, True])

    def test_cache_write_rounds_and_keeps_the_rest(self) -> None:
        torch = self.torch
        q = gen_ops.normal(self.rng, [1, 2, 2, 4], "f32")
        k = gen_ops.normal(self.rng, [1, 1, 2, 4], "f32")
        kc = torch.full([1, 1, 6, 4], float("nan"), dtype=torch.float16)
        kc[:, :, :3] = 0.5
        ref = gen_ops.attention_reference(q, k, k, "causal", past=3, k_cache=kc, v_cache=kc.clone())
        self.assertTrue(torch.equal(ref["k_cache"][:, :, 3:5], k.to(torch.float16)))
        self.assertTrue(bool(ref["k_cache"][:, :, 5].isnan().all()))
        self.assertTrue(bool((ref["k_cache"][:, :, :3] == 0.5).all()))
        self.assertFalse(bool(ref["out"].isnan().any()))

    def test_tol_fraction(self) -> None:
        torch = self.torch
        tol = {"exact": False, "atol": 1e-5, "rtol": 1e-3}
        e = torch.tensor([1.0, 0.0, float("nan")])
        self.assertEqual(gen_ops.tol_fraction(e, e, tol), 0.0)
        self.assertTrue(math.isinf(gen_ops.tol_fraction(torch.tensor([1.0, 0.0, 1.0]), e, tol)))
        a = torch.tensor([1.0, 2e-5, float("nan")])
        self.assertAlmostEqual(gen_ops.tol_fraction(a, e, tol), 2.0, places=6)
        self.assertAlmostEqual(gen_ops.tol_fraction(a, e, tol, torch.tensor([1.0, 4.0, 1.0])), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
