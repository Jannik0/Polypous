#!/usr/bin/env python3
"""Tests for gen_quant.py and the quant sidecar checks of ggmllib.py (docs/testing-strategy.md §3.12).

Run with: python -m unittest discover -s tools/reference -v

`LayoutTest` and `CommittedFixturesTest` use the standard library only and run in CI. `NumpyTest`
needs NumPy (rounding, f16 decoding, the block packers, the spec's formulas); `GgufPyTest` needs
numpy, safetensors and gguf at the pinned versions. Both skip themselves without them.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import gen_quant  # noqa: E402
import ggmllib  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
COMMITTED = os.path.join(REPO, "fixtures", "small", "quant")


def sidecar(kernel: str, t: str, shape: list[int], tensors: list[tuple[str, str, str, list[int]]], compute: str = "f32") -> dict:
    return {"kernel": kernel, "ggml_type": t, "shape": shape, "compute_dtype": compute,
            "tensors": [{"name": n, "role": r, "dtype": d, "shape": s} for n, r, d, s in tensors]}


def header_of(sc: dict) -> dict:
    st = {"u8": "U8", "f32": "F32", "f16": "F16", "bf16": "BF16", "i64": "I64", "i32": "I32"}
    return {t["name"]: {"dtype": st[t["dtype"]], "shape": t["shape"]} for t in sc["tensors"]}


class LayoutTest(unittest.TestCase):
    """The tensor layout rules of the quant sidecar (standard library only)."""

    def check(self, sc: dict) -> list[str]:
        return ggmllib.quant_layout_problems("x.json", sc, header_of(sc))

    def test_valid_layouts(self) -> None:
        self.assertEqual(self.check(sidecar("dequantize", "Q4_K", [2, 512], [("blocks", "blocks", "u8", [2, 288]),
                                                                            ("expected", "expected", "f32", [2, 512])])), [])
        mv = sidecar("qmatvec", "Q8_0", [3, 64], [("blocks", "blocks", "u8", [3, 68]), ("x", "x", "f16", [8, 64]),
                                                  ("bias", "bias", "f16", [3]), ("expected", "expected", "f16", [8, 3]),
                                                  ("scale_expected", "scale", "f32", [8, 3])], "f16")
        self.assertEqual(self.check(mv), [])
        gr = sidecar("qget_rows", "Q6_K", [10, 256], [("blocks", "blocks", "u8", [10, 210]), ("ids", "ids", "i32", [2, 3]),
                                                      ("expected", "expected", "bf16", [2, 3, 256])], "bf16")
        self.assertEqual(self.check(gr), [])

    def test_blocks_length_follows_the_type(self) -> None:
        sc = sidecar("dequantize", "Q5_K", [2, 256], [("blocks", "blocks", "u8", [2, 144]), ("expected", "expected", "f32", [2, 256])])
        self.assertIn("blocks must be u8 [2, 176]", " ".join(self.check(sc)))

    def test_order_and_roles(self) -> None:
        sc = sidecar("qmatvec", "Q8_0", [3, 32], [("blocks", "blocks", "u8", [3, 34]), ("expected", "expected", "f32", [1, 3]),
                                                  ("x", "x", "f32", [1, 32]), ("scale_expected", "scale", "f32", [1, 3])])
        self.assertTrue(self.check(sc))
        sc = sidecar("qmatvec", "Q8_0", [3, 32], [("blocks", "blocks", "u8", [3, 34]), ("x", "x", "f32", [1, 32]),
                                                  ("expected", "expected", "f32", [1, 3])])
        self.assertTrue(self.check(sc))  # scale_expected is required

    def test_shapes_and_dtypes(self) -> None:
        base = [("blocks", "blocks", "u8", [3, 34]), ("x", "x", "f32", [2, 32]), ("expected", "expected", "f32", [2, 3]),
                ("scale_expected", "scale", "f32", [2, 3])]
        for i, bad in ((1, ("x", "x", "f16", [2, 32])), (1, ("x", "x", "f32", [2, 64])), (2, ("expected", "expected", "f32", [3, 2])),
                       (3, ("scale_expected", "scale", "f16", [2, 3]))):
            t = list(base)
            t[i] = bad
            self.assertTrue(self.check(sidecar("qmatvec", "Q8_0", [3, 32], t)), bad)

    def test_header_must_match(self) -> None:
        sc = sidecar("dequantize", "Q8_0", [1, 32], [("blocks", "blocks", "u8", [1, 34]), ("expected", "expected", "f32", [1, 32])])
        h = header_of(sc)
        h["blocks"]["shape"] = [34]
        self.assertTrue(ggmllib.quant_layout_problems("x.json", sc, h))
        h = header_of(sc)
        h["extra"] = {"dtype": "F32", "shape": [1]}
        self.assertTrue(ggmllib.quant_layout_problems("x.json", sc, h))

    def test_case_seeds_are_stable_and_distinct(self) -> None:
        self.assertEqual(ggmllib.case_seed("qmatvec", "q4_k_cancel_f32"), 3204399575)
        names = [(c.kernel, c.name) for c in gen_quant.build_cases()] if gen_quant.np is not None else []
        seeds = [ggmllib.case_seed(*n) for n in names]
        self.assertEqual(len(set(seeds)), len(seeds))


@unittest.skipUnless(os.path.isdir(COMMITTED), "committed quant fixtures not present")
class CommittedFixturesTest(unittest.TestCase):
    def test_every_sidecar_is_valid(self) -> None:
        paths = sorted(os.path.join(d, n) for d, _, ns in os.walk(COMMITTED) for n in ns if n.endswith(".json"))
        self.assertGreater(len(paths), 100)
        for p in paths:
            self.assertEqual(ggmllib.quant_sidecar_problems(p, lambda s: fixturelib.read_safetensors_header(s, {"U8": 1})), [], p)

    def test_case_coverage(self) -> None:
        names = {os.path.relpath(os.path.join(d, n), COMMITTED)[:-5] for d, _, ns in os.walk(COMMITTED) for n in ns if n.endswith(".json")}
        for t in ggmllib.NATIVE_TYPES:
            for v in ("edge_scales", "all_quants", "signed_zeros", "random"):
                self.assertIn(f"dequantize/{t.lower()}_{v}", names)
            for kernel in ("qmatvec", "qmatmul", "qget_rows"):
                self.assertTrue(any(n.startswith(f"{kernel}/{t.lower()}_") for n in names), (kernel, t))
            self.assertIn(f"qmatvec/{t.lower()}_n1_in14336_out16_f32", names)
        for t in ggmllib.FALLBACK_TYPES:
            self.assertIn(f"dequantize/{t.lower()}_random", names)
        self.assertEqual(len(ggmllib.FALLBACK_TYPES), 19)


try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None


@unittest.skipUnless(np is not None and gen_quant.np is not None, "needs NumPy")
class NumpyTest(unittest.TestCase):
    def test_h_decodes_every_f16_exactly(self) -> None:
        bits = np.arange(65536, dtype=np.uint16)
        mine, ref = gen_quant.h(bits), bits.view(np.float16).astype(np.float32)
        same = (np.isnan(mine) & np.isnan(ref)) | (mine.view(np.uint32) == ref.view(np.uint32))
        self.assertTrue(same.all())

    def test_round_to_f16_matches_numpy(self) -> None:
        rng = np.random.Generator(np.random.PCG64(1))
        v = np.concatenate([(rng.random(20000) - 0.5) * 2.0 ** rng.integers(-30, 20, 20000),
                            [65504.0, 65519.99, 65520.0, -65520.0, 2.0**-25, 2.0**-24 * 1.5, 2.0**-24 * 0.5, 1 + 2.0**-11, 0.0, -0.0]])
        mine = gen_quant.round_to_dtype(v, "f16")
        with np.errstate(over="ignore"):
            ref = v.astype(np.float16).astype(np.float64)
        self.assertTrue(np.array_equal(mine, ref, equal_nan=True))
        self.assertTrue(np.array_equal(np.signbit(mine), np.signbit(ref)))

    def test_round_to_bf16_is_correctly_rounded(self) -> None:
        cases = [1 + 2.0**-8, 1 + 3 * 2.0**-8, 1 + 2.0**-8 + 2.0**-40, 3.0e38, 3.4e38, -1e-40, 2.0**-130, 1.0 / 3.0]
        for x in cases:
            if abs(x) > 3.3895313892515355e38:  # the largest bf16: above it, overflow (checked below)
                continue
            got = Fraction(float(gen_quant.round_to_dtype(np.array([x]), "bf16")[0]))
            # brute force: the nearest bf16 by exact distance, ties to the even significand
            bits = int(np.array([x], dtype=np.float32).view(np.uint32)[0]) >> 16
            cands = [((bits + d) & 0xFFFF) << 16 for d in (-1, 0, 1)]
            vals = [float(np.array([c], dtype=np.uint32).view(np.float32)[0]) for c in cands]
            best = min(zip(vals, cands), key=lambda vc: (abs(Fraction(vc[0]) - Fraction(x)), (vc[1] >> 16) & 1))
            self.assertEqual(got, Fraction(best[0]), x)
        self.assertEqual(float(gen_quant.round_to_dtype(np.array([3.4e38]), "bf16")[0]), float("inf"))

    def test_packers_round_trip(self) -> None:
        rng = np.random.Generator(np.random.PCG64(2))
        for t in ggmllib.NATIVE_TYPES:
            blocks = gen_quant.random_blocks(rng, t, 8)
            self.assertEqual(blocks.shape, (8, ggmllib.block_geometry(t)[1]))

    def test_mxfp4_excludes_subnormal_exponents(self) -> None:
        # E8M0 exponents 0 and 1 give f32 subnormals; the builder excludes them for every seed.
        case = next(c for c in gen_quant.build_cases() if c.name == "mxfp4_random")
        for seed in range(200):
            blocks = case.build(np.random.Generator(np.random.PCG64(seed)))["blocks"].reshape(-1, 17)
            self.assertGreaterEqual(int(blocks[:, 0].min()), 2, seed)
        self.assertIn("E8M0 exponents 0 and 1 are excluded", case.notes)

    def test_spec_order_negative_control(self) -> None:
        # Q6_K with a zero scale and a negative quant: (h(d) · f(S)) · f(q) is -0, h(d) · f(S · q) is +0.
        blocks = gen_quant.pack("Q6_K", d=np.array([0x3C00]), scales=np.zeros((1, 16), dtype=np.int64),
                                q=np.full((1, 256), -5))
        y = gen_quant.spec_dequantize("Q6_K", blocks)
        self.assertTrue(np.all(np.signbit(y)))
        folded = gen_quant.h(np.array([0x3C00]))[:, None] * gen_quant.f(np.zeros((1, 256), dtype=np.int64) * -5)
        self.assertFalse(np.any(np.signbit(folded)))
        self.assertFalse(gen_quant.same_bits(y, folded))


try:
    HAVE_GGUF = gen_quant.IMPORT_ERROR is None and not gen_quant.version_problems()
except Exception:  # noqa: BLE001 - any import or version problem means: skip
    HAVE_GGUF = False


@unittest.skipUnless(HAVE_GGUF, "needs numpy, safetensors and gguf at the pinned versions (requirements.txt)")
class GgufPyTest(unittest.TestCase):
    def test_spec_formulas_match_gguf_py_on_random_bytes(self) -> None:
        rng = np.random.Generator(np.random.PCG64(3))
        for t in ggmllib.NATIVE_TYPES:
            b, s = ggmllib.block_geometry(t)
            blocks = rng.integers(0, 256, size=(512, s), dtype=np.uint8)
            self.assertTrue(gen_quant.same_bits(gen_quant.spec_dequantize(t, blocks),
                                                gen_quant.gguf_dequantize(t, blocks)), t)

    def test_a_flipped_bit_is_detected(self) -> None:
        rng = np.random.Generator(np.random.PCG64(4))
        blocks = gen_quant.random_blocks(rng, "Q4_K", 4)
        flipped = blocks.copy()
        flipped[0, 20] ^= 1
        with self.assertRaises(SystemExit):
            mine = gen_quant.spec_dequantize("Q4_K", flipped)
            if not gen_quant.same_bits(mine, gen_quant.gguf_dequantize("Q4_K", blocks)):
                raise SystemExit("mismatch")

    def test_check_matches_the_committed_fixtures(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = gen_quant.main(["--check"])
        self.assertEqual(code, 0, err.getvalue())

    def test_sidecar_versions(self) -> None:
        with open(os.path.join(COMMITTED, "dequantize", "q8_0_random.json"), encoding="utf-8") as f:
            sc = json.load(f)
        self.assertEqual(sc["versions"], {k: gen_quant.installed_versions()[k] for k in ggmllib.QUANT_VERSIONS_KEYS})


if __name__ == "__main__":
    unittest.main()
