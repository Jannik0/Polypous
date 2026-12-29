#!/usr/bin/env python3
"""Tests for check_fixtures.py (size budget and sidecar validation).

Run with: python3 -m unittest discover -s tools/ci -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import check_fixtures  # noqa: E402
import fixturelib  # noqa: E402  (put on sys.path by check_fixtures)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLE = os.path.join(REPO, "fixtures", "small", "ops", "core.add", "same_shape_f32")
SESSION_SAMPLE = os.path.join(REPO, "fixtures", "small", "models", "decoder_layer")
MODEL_SAMPLE = os.path.join(REPO, "fixtures", "small", "models", "cnn")
GRADS = os.path.join(REPO, "fixtures", "small", "grads")
INIT = os.path.join(REPO, "fixtures", "small", "init")
TRAINING_SAMPLE = os.path.join(REPO, "fixtures", "small", "training", "bn_dropout")
TRAIN = os.path.join(REPO, "fixtures", "small", "train")
QUANT = os.path.join(REPO, "fixtures", "small", "quant")
GGUF = os.path.join(REPO, "fixtures", "small", "gguf")
LLM = os.path.join(REPO, "fixtures", "small", "llm")
LLAMA3_8B = os.path.join(REPO, "fixtures", "small", "llama3_8b")


def write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


class SizeBudgetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def test_small_tree_passes(self) -> None:
        write(os.path.join(self.root, "quant", "a.bin"), b"x" * 100)
        self.assertEqual(fixturelib.check_sizes(self.root, max_fixture=1000, max_total=10_000), [])

    def test_fixture_counts_all_files_of_a_case(self) -> None:
        # 600 + 600 bytes: each file is under the budget, the case together is not.
        write(os.path.join(self.root, "ops", "x", "c.safetensors"), b"x" * 600)
        write(os.path.join(self.root, "ops", "x", "c.json"), b"x" * 600)
        problems = fixturelib.check_sizes(self.root, max_fixture=1000, max_total=10_000)
        self.assertEqual(len(problems), 1)
        self.assertIn("ops/x/c: 1200 bytes", problems[0])

    def test_total_budget(self) -> None:
        for i in range(12):
            write(os.path.join(self.root, "ops", "x", f"c{i}.json"), b"x" * 900)
        problems = fixturelib.check_sizes(self.root, max_fixture=1000, max_total=10_000)
        self.assertEqual(len(problems), 1)
        self.assertIn("10800 bytes in total", problems[0])

    def test_defaults_are_the_documented_budget(self) -> None:
        self.assertEqual(fixturelib.MAX_FIXTURE_BYTES, 1024 * 1024)
        self.assertEqual(fixturelib.MAX_SMALL_TOTAL_BYTES, 50 * 1024 * 1024)


@unittest.skipUnless(os.path.exists(SAMPLE + ".json"), "committed fixtures not present")
class SidecarValidationTest(unittest.TestCase):
    """Copies one committed fixture and breaks it in different ways."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "ops", "core.add")
        os.makedirs(self.dir)
        for ext in (".json", ".safetensors"):
            shutil.copy(SAMPLE + ext, os.path.join(self.dir, "same_shape_f32" + ext))
        self.json = os.path.join(self.dir, "same_shape_f32.json")
        self.st = os.path.join(self.dir, "same_shape_f32.safetensors")

    def edit_sidecar(self, change) -> None:
        with open(self.json, encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(self.json, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_wrong_shape_in_sidecar(self) -> None:
        self.edit_sidecar(lambda s: s["outputs"][0].update(shape=[4, 3]))
        self.assertTrue(any("'out' is f32 [4, 3]" in p for p in check_fixtures.check(self.root)))

    def test_wrong_dtype_in_sidecar(self) -> None:
        self.edit_sidecar(lambda s: s["inputs"][0].update(dtype="f16"))
        self.assertTrue(any("'a' is f16" in p for p in check_fixtures.check(self.root)))

    def test_undeclared_tensor(self) -> None:
        self.edit_sidecar(lambda s: s["inputs"].pop())
        self.assertTrue(any("undeclared tensors ['b']" in p for p in check_fixtures.check(self.root)))

    def test_subnormal_values_are_rejected(self) -> None:
        # The last element of the file's data: the smallest positive f32 subnormal.
        with open(self.st, "r+b") as f:
            f.seek(-4, os.SEEK_END)
            f.write(struct.pack("<I", 1))
        self.assertTrue(any("has subnormal values at flat indices [11]" in p for p in check_fixtures.check(self.root)))

    def test_subnormal_detection_per_float_dtype(self) -> None:
        # f16 0x0001 and bf16 0x0001 are subnormal; 0x0400 (f16) and 0x0080 (bf16) are the smallest
        # normals, 0x8000 is -0.0, and ints are never checked.
        tensors = {
            "h": ("F16", [0x0400, 0x8000, 0x0001]),
            "b": ("BF16", [0x0080, 0x0000, 0x0001]),
            "f": ("F32", [0x00800000, 0x80000000, 0x7FC00000]),
            "i": ("I32", [1, 2, 3]),
        }
        header, data = {}, b""
        for name, (dtype, bits) in tensors.items():
            code = "H" if dtype in ("F16", "BF16") else "I"
            chunk = struct.pack(f"<{len(bits)}{code}", *bits)
            header[name] = {"dtype": dtype, "shape": [len(bits)], "data_offsets": [len(data), len(data) + len(chunk)]}
            data += chunk
        raw = json.dumps(header).encode()
        path = os.path.join(self.root, "t.safetensors")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw + data)
        problems = fixturelib.subnormal_problems(path, fixturelib.read_safetensors_header(path))
        self.assertEqual(len(problems), 2, problems)
        self.assertTrue(any("'h' has subnormal values at flat indices [2]" in p for p in problems))
        self.assertTrue(any("'b' has subnormal values at flat indices [2]" in p for p in problems))

    def params_after_inputs(self, sidecar: dict) -> None:
        """Moves input `b` into a `params` key right after `inputs` (the form for ops with params)."""
        items = list(sidecar.items())
        sidecar.clear()
        for key, value in items:
            if key == "inputs":
                sidecar["inputs"] = value[:1]
                sidecar["params"] = value[1:]
            else:
                sidecar[key] = value

    def test_params_key_after_inputs(self) -> None:
        self.edit_sidecar(self.params_after_inputs)
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_params_are_checked_against_the_file(self) -> None:
        def change(sidecar: dict) -> None:
            self.params_after_inputs(sidecar)
            sidecar["params"][0]["shape"] = [2]

        self.edit_sidecar(change)
        self.assertTrue(any("params tensor 'b' is f32 [2]" in p for p in check_fixtures.check(self.root)))

    def test_params_key_in_the_wrong_place(self) -> None:
        def change(sidecar: dict) -> None:
            sidecar["inputs"] = sidecar["inputs"][:1]
            sidecar["params"] = []

        self.edit_sidecar(change)
        self.assertTrue(any("differ from the schema" in p for p in check_fixtures.check(self.root)))

    def test_case_name_must_match_file(self) -> None:
        self.edit_sidecar(lambda s: s.update(case="other"))
        self.assertTrue(any("does not match the file name" in p for p in check_fixtures.check(self.root)))

    def test_exact_tolerance_must_be_zero(self) -> None:
        self.edit_sidecar(lambda s: s.update(tolerance={"exact": True, "atol": 1e-5, "rtol": 0.0}))
        self.assertTrue(any("bad tolerance" in p for p in check_fixtures.check(self.root)))

    def test_non_canonical_json(self) -> None:
        with open(self.json, encoding="utf-8") as f:
            text = f.read()
        with open(self.json, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace("\n", "\n ", 1))
        self.assertTrue(any("canonical" in p for p in check_fixtures.check(self.root)))

    def test_truncated_safetensors(self) -> None:
        with open(self.st, "rb") as f:
            data = f.read()
        write(self.st, data[:-4])
        self.assertTrue(any("tensor data covers" in p for p in check_fixtures.check(self.root)))

    def test_huge_header_length_is_refused_before_reading(self) -> None:
        write(self.st, (2**62).to_bytes(8, "little") + b"{}")
        self.assertTrue(any("header length" in p for p in check_fixtures.check(self.root)))

    def test_safetensors_without_sidecar(self) -> None:
        os.remove(self.json)
        self.assertEqual(check_fixtures.check(self.root), ["ops/core.add/same_shape_f32.safetensors: no JSON sidecar"])


OPS = os.path.join(REPO, "fixtures", "small", "ops")
ATTENTION_SAMPLE = os.path.join(OPS, "transformer.attention", "cache_decode_f32")
ROPE_SAMPLE = os.path.join(OPS, "transformer.rope", "freq_factors_partial_interleaved_f32")


def write_safetensors(path: str, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """A safetensors file of zeros with the given (dtype, shape) per tensor."""
    width = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "BOOL": 1}
    header, size = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = width[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [size, size + n]}
        size += n
    raw = json.dumps(header).encode()
    write(path, struct.pack("<Q", len(raw)) + raw + bytes(size))


@unittest.skipUnless(os.path.exists(ATTENTION_SAMPLE + ".json"), "committed schema 3 fixtures not present")
class Schema3ValidationTest(unittest.TestCase):
    """Op sidecar schema version 3 (testing-strategy.md §3.11): copies committed transformer cases
    (attention with the cache: `output_tolerances` and `scale_out`; rope with the `freq_factors`
    param) and breaks them."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for sample in (ATTENTION_SAMPLE, ROPE_SAMPLE):
            op = os.path.basename(os.path.dirname(sample))
            os.makedirs(os.path.join(self.root, "ops", op), exist_ok=True)
            for ext in (".json", ".safetensors"):
                shutil.copy(sample + ext, os.path.join(self.root, "ops", op, os.path.basename(sample) + ext))
        self.json = os.path.join(self.root, "ops", "transformer.attention", "cache_decode_f32.json")
        self.st = os.path.splitext(self.json)[0] + ".safetensors"

    def edit_sidecar(self, change, path: str | None = None) -> None:
        path = path or self.json
        with open(path, encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_samples_use_the_schema(self) -> None:
        with open(self.json, encoding="utf-8") as f:
            sidecar = json.load(f)
        self.assertEqual(sidecar["schema_version"], 3)
        self.assertEqual(sidecar["tolerance"]["scale"], "scale_out")
        self.assertEqual(list(sidecar["output_tolerances"]), ["new_k_cache", "new_v_cache"])

    def test_output_tolerances_is_required(self) -> None:
        self.edit_sidecar(lambda s: s.pop("output_tolerances"))
        self.assert_problem("differ from the schema")

    def test_output_tolerances_after_tolerance(self) -> None:
        def change(sidecar: dict) -> None:
            tols = sidecar.pop("output_tolerances")
            items = list(sidecar.items())
            sidecar.clear()
            for key, value in items:
                if key == "tolerance":
                    sidecar["output_tolerances"] = tols
                sidecar[key] = value

        self.edit_sidecar(change)
        self.assert_problem("differ from the schema")

    def test_schema_1_has_no_output_tolerances(self) -> None:
        self.edit_sidecar(lambda s: s.update(schema_version=1))
        self.assert_problem("differ from the schema")

    def test_schema_1_has_no_scale(self) -> None:
        def change(sidecar: dict) -> None:
            sidecar["schema_version"] = 1
            del sidecar["output_tolerances"]

        self.edit_sidecar(change)
        self.assert_problem("bad tolerance")

    def test_unknown_schema_version(self) -> None:
        self.edit_sidecar(lambda s: s.update(schema_version=4))
        self.assert_problem("differ from the schema")

    def test_output_tolerances_must_name_outputs(self) -> None:
        self.edit_sidecar(lambda s: s["output_tolerances"].update(k_cache={"exact": True, "atol": 0.0, "rtol": 0.0}))
        self.assert_problem("output_tolerances names 'k_cache', which is not an output")

    def test_output_tolerances_must_differ(self) -> None:
        self.edit_sidecar(lambda s: s["output_tolerances"].update(out=dict(s["tolerance"])))
        self.assert_problem("output_tolerances['out'] repeats `tolerance`")

    def test_output_tolerances_must_be_an_object(self) -> None:
        self.edit_sidecar(lambda s: s.update(output_tolerances=[]))
        self.assert_problem("output_tolerances must be an object")

    def test_exact_tolerance_has_no_scale(self) -> None:
        self.edit_sidecar(lambda s: s["output_tolerances"]["new_k_cache"].update(scale="scale_new_k_cache"))
        self.assert_problem("bad tolerance")

    def test_scale_must_be_a_name(self) -> None:
        self.edit_sidecar(lambda s: s["tolerance"].update(scale=1.0))
        self.assert_problem("bad tolerance")

    def test_scale_name_follows_the_output(self) -> None:
        self.edit_sidecar(lambda s: s["tolerance"].update(scale="scale_q"))
        self.assert_problem("the scale of output 'out' is 'scale_q', not 'scale_out'")

    def test_scale_not_referenced_is_undeclared(self) -> None:
        self.edit_sidecar(lambda s: s["tolerance"].pop("scale"))
        self.assert_problem("undeclared tensors ['scale_out']")

    def test_scale_missing_from_the_file(self) -> None:
        def change(sidecar: dict) -> None:
            sidecar["output_tolerances"]["new_v_cache"] = {"exact": False, "atol": 1e-5, "rtol": 0.0, "scale": "scale_new_v_cache"}

        self.edit_sidecar(change)
        self.assert_problem("scale tensor 'scale_new_v_cache' is missing from the safetensors file")

    def test_scale_must_not_be_a_declared_tensor(self) -> None:
        self.edit_sidecar(lambda s: s["inputs"].append({"name": "scale_out", "dtype": "f32", "shape": [1, 8, 1, 16]}))
        self.assert_problem("scale tensor 'scale_out' is also an input, param or output")

    def scale_file(self, dtype: str, shape: list[int]) -> None:
        """Replaces the case's tensors by zeros of the sidecar's dtypes and shapes, with scale_out as given."""
        with open(self.json, encoding="utf-8") as f:
            sidecar = json.load(f)
        dtypes = {"f32": "F32", "f16": "F16", "bf16": "BF16", "i64": "I64", "i32": "I32"}
        tensors = {e["name"]: (dtypes[e["dtype"]], e["shape"]) for role in ("inputs", "outputs") for e in sidecar[role]}
        tensors["scale_out"] = (dtype, shape)
        write_safetensors(self.st, tensors)

    def test_rebuilt_file_is_clean(self) -> None:
        self.scale_file("F32", [1, 8, 1, 16])
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_scale_must_be_f32(self) -> None:
        self.scale_file("F16", [1, 8, 1, 16])
        self.assert_problem("scale tensor 'scale_out' is F16 [1, 8, 1, 16], expected F32 [1, 8, 1, 16]")

    def test_scale_must_have_the_output_shape(self) -> None:
        self.scale_file("F32", [1, 8, 16])
        self.assert_problem("scale tensor 'scale_out' is F32 [1, 8, 16], expected F32 [1, 8, 1, 16]")

    def test_params_key_with_schema_3(self) -> None:
        rope = os.path.join(self.root, "ops", "transformer.rope", "freq_factors_partial_interleaved_f32.json")

        def change(sidecar: dict) -> None:
            sidecar["params"][0]["shape"] = [5]

        self.edit_sidecar(change, rope)
        self.assert_problem("params tensor 'freq_factors' is f32 [5]")


@unittest.skipUnless(os.path.isdir(MODEL_SAMPLE), "committed model fixtures not present")
class ModelValidationTest(unittest.TestCase):
    """Copies the committed CNN model (graph, weights, one case) and breaks it in different ways."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "models", "cnn")
        os.makedirs(self.dir)
        for name in ("model.graph.json", "model.safetensors", "batch1_f32.json", "batch1_f32.safetensors"):
            shutil.copy(os.path.join(MODEL_SAMPLE, name), os.path.join(self.dir, name))
        self.json = os.path.join(self.dir, "batch1_f32.json")
        self.graph = os.path.join(self.dir, "model.graph.json")
        self.weights = os.path.join(self.dir, "model.safetensors")

    def edit(self, path: str, change) -> None:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(doc))

    def problems(self) -> list[str]:
        return check_fixtures.check(self.root)

    def assert_problem(self, text: str) -> None:
        problems = self.problems()
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_graph_and_weights_are_one_fixture(self) -> None:
        sizes = fixturelib.fixture_sizes(self.root)
        self.assertEqual(sorted(sizes), ["models/cnn/batch1_f32", "models/cnn/model"])
        self.assertEqual(
            sizes["models/cnn/model"], os.path.getsize(self.graph) + os.path.getsize(self.weights)
        )

    def test_param_missing_from_the_weights(self) -> None:
        self.edit(self.graph, lambda g: g["params"].append({"name": "extra.weight", "dtype": "float", "shape": [2]}))
        self.assert_problem("param 'extra.weight' is missing")

    def test_weight_that_is_not_a_param(self) -> None:
        self.edit(self.graph, lambda g: g["params"].pop())
        self.assert_problem("tensor 'fc.bias' is not a param of the graph")

    def test_weight_with_another_shape(self) -> None:
        self.edit(self.graph, lambda g: g["params"][-1].update(shape=[11]))
        self.assert_problem("param 'fc.bias' is F32 [10], the graph declares F32 [11]")

    def test_case_inputs_must_match_the_graph(self) -> None:
        self.edit(self.graph, lambda g: g["inputs"][0].update(name="x"))
        self.assert_problem("inputs ['image'] differ from the graph's inputs ['x']")

    def test_case_outputs_must_match_the_graph(self) -> None:
        self.edit(self.json, lambda s: s["outputs"].append({"name": "probs", "dtype": "f32", "shape": [1, 10]}))
        self.assert_problem("outputs ['logits', 'probs'] differ from the graph's outputs ['logits']")

    def test_input_must_have_the_compute_dtype(self) -> None:
        self.edit(self.json, lambda s: s.update(compute_dtype="f16"))
        self.assert_problem("input 'image' is f32, the compute dtype is f16")

    def test_unknown_compute_dtype(self) -> None:
        self.edit(self.json, lambda s: s.update(compute_dtype="f64"))
        self.assert_problem("compute_dtype 'f64' is not one of")

    def test_sidecar_shape_against_the_file(self) -> None:
        self.edit(self.json, lambda s: s["outputs"][0].update(shape=[2, 10]))
        self.assert_problem("outputs tensor 'logits' is f32 [2, 10] in the sidecar, F32 [1, 10] in the file")

    def test_model_name_must_match_the_directory(self) -> None:
        self.edit(self.json, lambda s: s.update(model="mlp"))
        self.assert_problem("model 'mlp' does not match the directory name")

    def test_keys_follow_the_model_schema(self) -> None:
        self.edit(self.json, lambda s: s.pop("compute_dtype"))
        self.assert_problem("differ from the schema")

    def test_subnormal_weight(self) -> None:
        with open(self.weights, "r+b") as f:
            f.seek(-4, os.SEEK_END)
            f.write(struct.pack("<I", 1))
        self.assert_problem("model.safetensors: tensor 'fc.weight' has subnormal values")

    def test_missing_graph(self) -> None:
        os.remove(self.graph)
        self.assertEqual(self.problems(), [f"{self.dir}: no model.graph.json"])

    def test_case_without_tensors(self) -> None:
        os.remove(os.path.join(self.dir, "batch1_f32.safetensors"))
        self.assert_problem("batch1_f32.safetensors")

    def test_model_without_cases(self) -> None:
        for ext in (".json", ".safetensors"):
            os.remove(os.path.join(self.dir, "batch1_f32" + ext))
        self.assertEqual(self.problems(), [f"{self.dir}: no cases"])

    def test_unexpected_files(self) -> None:
        write(os.path.join(self.dir, "notes.txt"), b"x")
        write(os.path.join(self.root, "models", "stray.json"), b"{}")
        problems = self.problems()
        self.assertTrue(any("notes.txt: unexpected file in a model directory" in p for p in problems), problems)
        self.assertIn("models/stray.json: a file directly in models/ (expected models/<model>/)", problems)


@unittest.skipUnless(os.path.isdir(GRADS), "committed gradient fixtures not present")
class SessionModelValidationTest(unittest.TestCase):
    """Copies the committed session model `decoder_layer` and breaks it in different ways."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "models", "decoder_layer")
        shutil.copytree(SESSION_SAMPLE, self.dir)
        self.json = os.path.join(self.dir, "kv_f16.json")

    def edit(self, path: str, change) -> None:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(doc))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_past_must_follow_the_steps(self) -> None:
        self.edit(self.json, lambda d: d["steps"][2].update(past=7))
        self.assert_problem("has past 7, the earlier steps' seq sum to 8")

    def test_tolerance_follows_the_cache_dtype(self) -> None:
        self.edit(self.json, lambda d: d.update(tolerance={"exact": False, "atol": 3e-4, "rtol": 1e-4}))
        self.assert_problem("testing-strategy.md §2")

    def test_cache_dtype_must_match_the_graph(self) -> None:
        self.edit(self.json, lambda d: d.update(graph="model.graph.json"))
        self.assert_problem("kv_cache f16 but the graph's state dtypes are ['float']")

    def test_state_dims_name_the_state_symbols(self) -> None:
        self.edit(self.json, lambda d: d["state_dims"].update(seq=4))
        self.assert_problem("state_dims")

    def test_step_tensors_are_the_graph_inputs(self) -> None:
        self.edit(self.json, lambda d: d["steps"][0]["inputs"].reverse())
        self.assert_problem("step 'prefill' inputs")

    def test_graphs_differ_only_in_the_state_dtypes(self) -> None:
        self.edit(os.path.join(self.dir, "model_kv_f16.graph.json"), lambda g: g["nodes"][0]["attrs"].update(eps=1e-5))
        self.assert_problem("differs from model.graph.json in more than the state dtypes")

    def test_keys_follow_the_schema(self) -> None:
        self.edit(self.json, lambda d: d.pop("state_dims"))
        self.assert_problem("differ from the schema")

    def test_unexpected_files(self) -> None:
        with open(os.path.join(self.dir, "notes.txt"), "w") as f:
            f.write("x")
        self.assert_problem("unexpected file in a model directory")


class GradSidecarValidationTest(unittest.TestCase):
    """Copies committed gradient fixtures (schema version 2, testing-strategy.md §3.6) and breaks them."""

    CASES = {
        "linear": ("nn.linear", "2d_f32"),
        "dropout": ("nn.dropout", "train_p05_f32"),
        "bn": ("nn.batch_norm", "train_rank2_f32"),
        "split": ("core.split", "even_f32"),
        "gather": ("core.gather", "repeated_dim0_f32"),
    }

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for op, name in self.CASES.values():
            os.makedirs(os.path.join(self.root, "grads", op), exist_ok=True)
            for ext in (".json", ".safetensors"):
                shutil.copy(os.path.join(GRADS, op, name + ext), os.path.join(self.root, "grads", op, name + ext))

    def path(self, key: str, ext: str = ".json") -> str:
        op, name = self.CASES[key]
        return os.path.join(self.root, "grads", op, name + ext)

    def edit(self, key: str, change) -> None:
        with open(self.path(key), encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(self.path(key), "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_schema_version_must_be_2(self) -> None:
        self.edit("linear", lambda s: s.update(schema_version=1))
        self.assert_problem("schema_version 1 is not 2")

    def test_a_schema_1_sidecar_is_refused_under_grads(self) -> None:
        op_dir = os.path.join(self.root, "grads", "core.add")
        os.makedirs(op_dir)
        for ext in (".json", ".safetensors"):
            shutil.copy(SAMPLE + ext, os.path.join(op_dir, "same_shape_f32" + ext))
        self.assert_problem("differ from schema 2")

    def test_keys_in_order(self) -> None:
        def swap(s: dict) -> None:
            items = list(s.items())
            i = [k for k, _ in items].index("upstream")
            items[i], items[i + 1] = items[i + 1], items[i]
            s.clear()
            s.update(items)

        self.edit("linear", swap)
        self.assert_problem("differ from schema 2")

    def test_mask_only_for_dropout_in_training_mode(self) -> None:
        self.edit("dropout", lambda s: s.update(mode="inference"))
        self.assert_problem("differ from schema 2")

    def test_running_stats_only_for_batch_norm_in_training_mode(self) -> None:
        self.edit("bn", lambda s: s.update(mode="inference"))
        self.assert_problem("differ from schema 2")

    def test_training_mode_only_for_dropout_and_batch_norm(self) -> None:
        self.edit("linear", lambda s: s.update(mode="training"))
        self.assert_problem("have training-mode cases")

    def test_unknown_mode(self) -> None:
        self.edit("linear", lambda s: s.update(mode="eval"))
        self.assert_problem("mode 'eval' is not one of")

    def test_mask_must_have_x_shape(self) -> None:
        self.edit("dropout", lambda s: s["mask"].update(shape=[4, 3]))
        self.assert_problem("mask must be named mask and have x's shape")

    def test_upstream_for_every_float_port(self) -> None:
        self.edit("split", lambda s: s["upstream"].pop())
        self.assert_problem("upstream ports ['0', '1'] differ from the float output ports ['0', '1', '2']")

    def test_upstream_name_follows_the_port(self) -> None:
        self.edit("linear", lambda s: s["upstream"][0].update(name="grad_y"))
        self.assert_problem("must be grad_out")

    def test_no_gradient_for_running_stats(self) -> None:
        self.edit("bn", lambda s: s["gradients"].append(
            {"name": "grad_running_mean", "of": "running_mean", "dtype": "f32", "shape": [3]}))
        self.assert_problem("every param but the running statistics")

    def test_gradient_of_every_float_input_and_param(self) -> None:
        self.edit("linear", lambda s: s["gradients"].pop())
        self.assert_problem("gradients are of ['x', 'weight']")

    def test_integer_inputs_get_no_gradient(self) -> None:
        self.edit("gather", lambda s: s["gradients"].append(
            {"name": "grad_index", "of": "index", "dtype": "f32", "shape": [4, 4]}))
        self.assert_problem("gradients are of ['x', 'index']")

    def test_gradient_shape(self) -> None:
        self.edit("linear", lambda s: s["gradients"][0].update(shape=[6, 3]))
        self.assert_problem("must be grad_x with x's shape")

    def test_running_stats_names(self) -> None:
        self.edit("bn", lambda s: s["running_stats"].reverse())
        self.assert_problem("running_stats must be new_running_mean, new_running_var")

    def test_gradients_are_f32(self) -> None:
        self.edit("linear", lambda s: s["gradients"][0].update(dtype="f16"))
        self.assert_problem("gradients tensor 'grad_x' is f16, not f32")

    def test_case_name_ends_in_f32(self) -> None:
        for ext in (".json", ".safetensors"):
            os.rename(self.path("linear", ext), self.path("linear", ext).replace("2d_f32", "2d"))
        with open(self.path("linear").replace("2d_f32", "2d"), encoding="utf-8") as f:
            sidecar = json.load(f)
        sidecar["case"] = "2d"
        with open(self.path("linear").replace("2d_f32", "2d"), "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))
        self.assert_problem("gradient case names end in _f32")

    def test_bad_gradient_tolerance(self) -> None:
        self.edit("linear", lambda s: s.update(gradient_tolerance={"exact": False, "atol": -1.0, "rtol": 0.0}))
        self.assert_problem("bad tolerance")

    def test_sidecar_against_the_file(self) -> None:
        self.edit("linear", lambda s: s["outputs"][0].update(shape=[3, 5]))
        self.assert_problem("outputs tensor 'out' is f32 [3, 5] in the sidecar, F32 [3, 4] in the file")

    def test_undeclared_tensor(self) -> None:
        self.edit("bn", lambda s: s.update(running_stats=s["running_stats"][:1]))
        self.assert_problem("undeclared tensors ['new_running_var']")

    def test_subnormal_gradient(self) -> None:
        header = fixturelib.read_safetensors_header(self.path("linear", ".safetensors"))
        start = header["grad_x"]["data_offsets"][0]
        with open(self.path("linear", ".safetensors"), "r+b") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            f.seek(8 + n + start)
            f.write(struct.pack("<I", 1))
        self.assert_problem("tensor 'grad_x' has subnormal values at flat indices [0]")

    def test_file_directly_in_grads(self) -> None:
        write(os.path.join(self.root, "grads", "stray.json"), b"{}")
        self.assert_problem("grads/stray.json: not in grads/<op>/")


class CommittedFixturesTest(unittest.TestCase):
    def test_committed_fixtures_are_clean(self) -> None:
        self.assertEqual(check_fixtures.check(os.path.join(REPO, "fixtures", "small")), [])


class InitValidationTest(unittest.TestCase):
    """Copies committed initial-value fixtures (testing-strategy.md §3.9) and breaks them."""

    CASES = {"kaiming": ("kaiming_normal", "conv2d_weight"), "uniform": ("uniform", "unused")}

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for kind, name in self.CASES.values():
            os.makedirs(os.path.join(self.root, "init", kind), exist_ok=True)
            for ext in (".json", ".safetensors"):
                shutil.copy(os.path.join(INIT, kind, name + ext), os.path.join(self.root, "init", kind, name + ext))

    def edit(self, key: str, change) -> None:
        kind, name = self.CASES[key]
        path = os.path.join(self.root, "init", kind, name + ".json")
        with open(path, encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_keys(self) -> None:
        self.edit("uniform", lambda s: s.pop("notes"))
        self.assert_problem("differ from the schema")

    def test_kind_must_match_the_directory(self) -> None:
        self.edit("uniform", lambda s: s.update(kind="normal"))
        self.assert_problem("does not match the directory name")

    def test_fans_must_match_the_shape(self) -> None:
        self.edit("kaiming", lambda s: s["param"]["fans"].update(fan_in=1))
        self.assert_problem("differ from the fans of its shape")

    def test_fan_kind_needs_a_role_with_fans(self) -> None:
        self.edit("kaiming", lambda s: s["param"].update(role={"op": "nn.linear", "param": "bias"}, fans=None))
        self.assert_problem("needs a role with fans")

    def test_fans_without_a_role_with_fans(self) -> None:
        self.edit("uniform", lambda s: s["param"].update(fans={"fan_in": 1, "fan_out": 1}))
        self.assert_problem("must be null")

    def test_tolerance(self) -> None:
        self.edit("uniform", lambda s: s.update(tolerance={"ulp": 1}))
        self.assert_problem("tolerance must be")
        self.edit("uniform", lambda s: s.update(tolerance={"exact": True, "atol": 0, "rtol": 0}))
        self.assert_problem("tolerance must be")

    def test_values_shape(self) -> None:
        self.edit("uniform", lambda s: s["param"].update(shape=[7, 5]))
        self.assert_problem("with the param's shape")


class TrainingValidationTest(unittest.TestCase):
    """Copies the committed bn_dropout training model (testing-strategy.md §3.10) and breaks it."""

    CASE = "batch4_step3_f32"

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "training", "bn_dropout")
        os.makedirs(self.dir)
        for name in ("model.graph.json", "model.safetensors", self.CASE + ".json", self.CASE + ".safetensors"):
            shutil.copy(os.path.join(TRAINING_SAMPLE, name), os.path.join(self.dir, name))
        self.json = os.path.join(self.dir, self.CASE + ".json")
        self.graph = os.path.join(self.dir, "model.graph.json")

    def edit(self, path: str, change) -> None:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(doc))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_keys_follow_the_mode(self) -> None:
        self.edit(self.json, lambda s: s.update(mode="inference"))
        self.assert_problem("differ from schema 2 for mode 'inference'")

    def test_schema_version(self) -> None:
        self.edit(self.json, lambda s: s.update(schema_version=1))
        self.assert_problem("is not 2")

    def test_training_seed_and_step(self) -> None:
        self.edit(self.json, lambda s: s.update(training={"seed": -1, "step": 3}))
        self.assert_problem("both u64")

    def test_masks_name_every_dropout_path(self) -> None:
        self.edit(self.json, lambda s: s["masks"].pop())
        self.assert_problem("masks must be mask/<node path>")

    def test_running_stats_name_every_statistic(self) -> None:
        self.edit(self.json, lambda s: s["running_stats"].pop())
        self.assert_problem("running_stats must be")

    def test_gradients_only_of_trainable_params(self) -> None:
        def add(s: dict) -> None:
            s["gradients"].append({"name": "grad/bn.running_mean", "param": "bn.running_mean", "dtype": "f32", "shape": [3]})
        self.edit(self.json, add)
        self.assert_problem("gradients must be grad/<param> of trainable params")

    def test_a_param_marked_untrainable_has_no_gradient(self) -> None:
        self.edit(self.graph, lambda g: g["params"][0].update(trainable=False))
        self.assert_problem("gradients must be grad/<param> of trainable params")

    def test_upstream_names_the_output(self) -> None:
        self.edit(self.json, lambda s: s["upstream"][0].update(output="z"))
        self.assert_problem("upstream must be")

    def test_only_f32(self) -> None:
        self.edit(self.json, lambda s: s.update(compute_dtype="f16"))
        self.assert_problem("compute_dtype must be f32")

    def test_mask_must_be_bool(self) -> None:
        self.edit(self.json, lambda s: s["masks"][0].update(dtype="f32"))
        self.assert_problem("must be bool")

    def test_file_directly_in_training(self) -> None:
        write(os.path.join(self.root, "training", "stray.json"), b"{}")
        self.assert_problem("a file directly in training/")


class TrainValidationTest(unittest.TestCase):
    """Copies committed training component fixtures (testing-strategy.md §3.7) and breaks them."""

    CASES = {
        "sgd": ("optimizer.sgd", "momentum"),
        "plain": ("optimizer.sgd", "weight_decay"),
        "adam": ("optimizer.adam", "defaults"),
        "clip": ("gradient_clip", "clipped"),
        "cosine": ("schedule.cosine", "warmup5"),
        "step": ("schedule.step", "every3"),
        "mse": ("loss.mse", "random"),
        "ce": ("loss.cross_entropy", "smoothing_0_1"),
        "bce": ("loss.binary_cross_entropy", "logits_large"),
    }

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for component, name in self.CASES.values():
            os.makedirs(os.path.join(self.root, "train", component), exist_ok=True)
            for ext in (".json", ".safetensors"):
                src = os.path.join(TRAIN, component, name + ext)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(self.root, "train", component, name + ext))

    def path(self, key: str, ext: str = ".json") -> str:
        component, name = self.CASES[key]
        return os.path.join(self.root, "train", component, name + ext)

    def edit(self, key: str, change) -> None:
        with open(self.path(key), encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(self.path(key), "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_schema_version(self) -> None:
        self.edit("adam", lambda s: s.update(schema_version=2))
        self.assert_problem("schema_version 2 is not 1")

    def test_keys_in_order(self) -> None:
        def swap(s: dict) -> None:
            items = list(s.items())
            items[4], items[5] = items[5], items[4]
            s.clear()
            s.update(items)

        self.edit("adam", swap)
        self.assert_problem("differ from the schema")

    def test_values_only_for_schedules(self) -> None:
        self.edit("adam", lambda s: s.update(values=[]))
        self.assert_problem("differ from the schema")

    def test_unknown_component(self) -> None:
        self.edit("adam", lambda s: s.update(component="optimizer.rmsprop"))
        self.assert_problem("component 'optimizer.rmsprop' is not one of")

    def test_component_must_match_the_directory(self) -> None:
        self.edit("adam", lambda s: s.update(component="optimizer.adamw", config={"kind": "adamw"}))
        self.assert_problem("does not match the directory name")

    def test_case_name_must_match_file(self) -> None:
        self.edit("clip", lambda s: s.update(case="other"))
        self.assert_problem("does not match the file name")

    def test_config_kind_and_fields(self) -> None:
        self.edit("adam", lambda s: s.update(config={"kind": "sgd"}))
        self.assert_problem("needs kind 'adam'")
        self.edit("adam", lambda s: s.update(config={"kind": "adam", "momentum": 0.9}))
        self.assert_problem("needs kind 'adam'")

    def test_optimizer_state_outputs(self) -> None:
        # momentum ≠ 0 has a momentum_buffer per step.
        self.edit("sgd", lambda s: s["config"].pop("momentum"))
        self.assert_problem("outputs ['param_1', 'param_2', 'param_3']")
        self.edit("plain", lambda s: s["config"].update(momentum=0.5))
        self.assert_problem("'momentum_buffer_1'")

    def test_optimizer_tolerance(self) -> None:
        self.edit("adam", lambda s: s.update(tolerance={"exact": False, "atol": 1e-5, "rtol": 1e-6}))
        self.assert_problem("tolerance must be")

    def test_optimizer_shapes(self) -> None:
        self.edit("adam", lambda s: s["outputs"][0].update(shape=[8, 4]))
        self.assert_problem("every tensor has the param's shape")

    def test_sidecar_against_the_file(self) -> None:
        def reshape(s: dict) -> None:
            for e in s["inputs"] + s["outputs"]:
                e["shape"] = [32]

        self.edit("adam", reshape)
        self.assert_problem("is f32 [32] in the sidecar, F32 [4, 8] in the file")

    def test_clip_names_and_shapes(self) -> None:
        self.edit("clip", lambda s: s["outputs"][0].update(name="total"))
        self.assert_problem("outputs ['total_norm'")
        self.edit("clip", lambda s: s["outputs"][0].update(name="total_norm", shape=[]))
        self.assert_problem("total_norm has shape [1]")

    def test_clip_config(self) -> None:
        self.edit("clip", lambda s: s.update(config={"max_norm": 0}))
        self.assert_problem("max_norm")

    def test_clip_tolerance(self) -> None:
        self.edit("clip", lambda s: s.update(tolerance={"exact": False, "atol": 1e-6, "rtol": 1e-6}))
        self.assert_problem("tolerance must be")

    def test_schedule_values_per_step(self) -> None:
        self.edit("step", lambda s: s.update(values=s["values"][:-1]))
        self.assert_problem("values must be total_steps (10) finite numbers")

    def test_schedule_tolerances(self) -> None:
        self.edit("step", lambda s: s.update(tolerance={"exact": False, "atol": 1e-15, "rtol": 0}))
        self.assert_problem("tolerance must be {'exact': True")
        self.edit("cosine", lambda s: s.update(tolerance={"exact": False, "atol": 1e-14, "rtol": 0}))
        self.assert_problem("tolerance must be {'exact': False, 'atol': 1e-15")

    def test_schedule_config(self) -> None:
        self.edit("cosine", lambda s: s["config"]["schedule"].update(gamma=0.1))
        self.assert_problem("schedule needs kind 'cosine'")
        self.edit("cosine", lambda s: s["config"].pop("total_steps"))
        self.assert_problem("must have exactly the keys lr, total_steps, schedule")

    def test_schedule_has_no_tensors(self) -> None:
        shutil.copy(self.path("clip", ".safetensors"), self.path("step", ".safetensors"))
        self.assert_problem("a schedule case has no safetensors file")
        self.edit("step", lambda s: s.update(inputs=[{"name": "x", "dtype": "f32", "shape": [1]}]))
        self.assert_problem("a schedule case has no inputs and no outputs")

    def test_subnormal_state(self) -> None:
        header = fixturelib.read_safetensors_header(self.path("adam", ".safetensors"))
        start = header["exp_avg_2"]["data_offsets"][0]
        with open(self.path("adam", ".safetensors"), "r+b") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            f.seek(8 + n + start)
            f.write(struct.pack("<I", 1))
        self.assert_problem("tensor 'exp_avg_2' has subnormal values at flat indices [0]")

    def test_safetensors_without_sidecar(self) -> None:
        os.remove(self.path("clip"))
        self.assert_problem("no JSON sidecar")

    def test_loss_config(self) -> None:
        self.edit("ce", lambda s: s["config"].update(label_smoothing=1.5))
        self.assert_problem("label_smoothing must be a number in [0, 1]")
        self.edit("ce", lambda s: s.update(config={"kind": "cross_entropy", "with_logits": True}))
        self.assert_problem("needs kind 'cross_entropy' and only the fields ['label_smoothing']")
        self.edit("bce", lambda s: s["config"].update(with_logits=1))
        self.assert_problem("with_logits a bool")
        self.edit("mse", lambda s: s["config"].update(prediction="y_hat"))
        self.assert_problem("(no prediction or target)")
        self.edit("mse", lambda s: s.update(config={"kind": "l1"}))
        self.assert_problem("needs kind 'mse'")

    def test_loss_names(self) -> None:
        self.edit("mse", lambda s: s["outputs"][1].update(name="grad_x"))
        self.assert_problem("outputs ['loss', 'grad_prediction']")

    def test_loss_shapes(self) -> None:
        self.edit("mse", lambda s: s["outputs"][0].update(shape=[]))
        self.assert_problem("loss has shape [1]")

    def test_loss_target_dtypes(self) -> None:
        # Class indices are i64 (testing-strategy.md §3.7), and only for cross_entropy.
        self.edit("ce", lambda s: s["inputs"][1].update(dtype="i32"))
        self.assert_problem("cross_entropy needs a prediction [B, C] and i64 class indices [B]")
        self.edit("ce", lambda s: s["inputs"][1].update(dtype="f32"))
        self.assert_problem("cross_entropy needs a prediction [B, C] and i64 class indices [B]")
        self.edit("mse", lambda s: s["inputs"][1].update(dtype="i64"))
        self.assert_problem("training component tensors are f32 (class indices i64)")

    def test_loss_target_shape(self) -> None:
        self.edit("ce", lambda s: s["inputs"][1].update(shape=[16, 1]))
        self.assert_problem("cross_entropy needs a prediction [B, C]")
        self.edit("bce", lambda s: s["inputs"][1].update(shape=[12]))
        self.assert_problem("the target has the prediction's shape (no broadcasting)")

    def test_loss_tolerance(self) -> None:
        self.edit("bce", lambda s: s.update(tolerance={"exact": False, "atol": 1e-5, "rtol": 1e-2}))
        self.assert_problem("tolerance must be")

    def test_file_directly_in_train(self) -> None:
        write(os.path.join(self.root, "train", "stray.json"), b"{}")
        self.assert_problem("train/stray.json: not in train/<component>/")


@unittest.skipUnless(os.path.isdir(QUANT), "committed quant fixtures not present")
class QuantValidationTest(unittest.TestCase):
    """Copies committed quant fixtures (testing-strategy.md §3.12, quant sidecar schema 1) and breaks them."""

    CASES = ("qmatvec/q4_k_n8_in256_out33_bias_f32", "dequantize/q6_k_random", "qget_rows/q8_0_i32_bf16")

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for case in self.CASES:
            os.makedirs(os.path.join(self.root, "quant", case.split("/")[0]), exist_ok=True)
            for ext in (".json", ".safetensors"):
                shutil.copy(os.path.join(QUANT, case + ext), os.path.join(self.root, "quant", case + ext))
        self.json = os.path.join(self.root, "quant", self.CASES[0] + ".json")

    def edit(self, change, path: str | None = None) -> None:
        path = path or self.json
        with open(path, encoding="utf-8") as f:
            sidecar = json.load(f)
        change(sidecar)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(sidecar))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_keys_in_order(self) -> None:
        self.edit(lambda s: s.update(notes=s.pop("notes")))
        self.assert_problem("differ from the schema")

    def test_kernel_must_match_the_directory(self) -> None:
        self.edit(lambda s: s.update(kernel="qmatmul"))
        self.assert_problem("equal the directory name")

    def test_case_name_starts_with_the_type(self) -> None:
        self.edit(lambda s: s.update(ggml_type="Q5_K", shape=s["shape"]))
        self.assert_problem("must start with q5_k_")

    def test_fallback_types_only_for_dequantize(self) -> None:
        self.edit(lambda s: s.update(ggml_type="Q4_0"))
        self.assert_problem("is not a native type")

    def test_blocks_length_follows_type_and_shape(self) -> None:
        self.edit(lambda s: s.update(shape=[33, 512]))
        self.assert_problem("blocks must be u8 [33, 288]")

    def test_tolerance_of_the_spec(self) -> None:
        self.edit(lambda s: s["tolerance"].update(atol=1e-4))
        self.assert_problem("tolerance")
        self.edit(lambda s: s["tolerance"].update(atol=1e-5, rtol=1e-3, scale="other"))
        self.assert_problem("tolerance")

    def test_sidecar_against_the_file(self) -> None:
        self.edit(lambda s: s["tensors"][1].update(shape=[8, 255]))
        self.assert_problem("tensor 'x' is f32 [8, 255] in the sidecar")

    def test_tensor_order_and_roles(self) -> None:
        self.edit(lambda s: s["tensors"].insert(1, s["tensors"].pop(2)))
        self.assert_problem("differ from")
        self.edit(lambda s: s["tensors"].insert(2, s["tensors"].pop(1)))
        self.edit(lambda s: s["tensors"][4].update(role="expected"))
        self.assert_problem("differ from")

    def test_dequantize_compute_dtype_is_f32(self) -> None:
        self.edit(lambda s: s.update(compute_dtype="f16"), os.path.join(self.root, "quant", self.CASES[1] + ".json"))
        self.assert_problem("compute_dtype 'f16' (dequantize: f32)")

    def test_ids_dtype(self) -> None:
        self.edit(lambda s: s["tensors"][1].update(dtype="f32"), os.path.join(self.root, "quant", self.CASES[2] + ".json"))
        self.assert_problem("tensor 'ids' is f32")

    def test_subnormal_expected_value(self) -> None:
        st = os.path.join(self.root, "quant", self.CASES[1] + ".safetensors")
        start = fixturelib.read_safetensors_header(st, {"U8": 1})["expected"]["data_offsets"][0]
        with open(st, "r+b") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            f.seek(8 + n + start)
            f.write(struct.pack("<I", 1))
        self.assert_problem("tensor 'expected' has subnormal values at flat indices [0]")

    def test_unexpected_files(self) -> None:
        write(os.path.join(self.root, "quant", "stray.json"), b"{}")
        write(os.path.join(self.root, "quant", "dequantize", "x.bin"), b"")
        self.assert_problem("quant/stray.json: not in quant/<kernel>/")
        self.assert_problem("quant/dequantize/x.bin: only <case>.json and <case>.safetensors")

    def test_u8_is_not_an_op_dtype(self) -> None:
        # The op sidecars keep their dtypes: a U8 tensor there is still an error.
        st = os.path.join(self.root, "quant", self.CASES[1] + ".safetensors")
        with self.assertRaises(fixturelib.FixtureError):
            fixturelib.read_safetensors_header(st)


@unittest.skipUnless(os.path.isdir(GGUF), "committed GGUF files not present")
class GgufValidationTest(unittest.TestCase):
    """Copies committed GGUF test files (testing-strategy.md §3.12, expectation schema 1) and breaks them."""

    CASES = ("alignment_64", "err_duplicate_key", "err_offset_gap", "real_ggml_vocab_aquila")

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "gguf")
        os.makedirs(self.dir)
        for case in self.CASES:
            for ext in (".json", ".gguf"):
                if os.path.exists(os.path.join(GGUF, case + ext)):
                    shutil.copy(os.path.join(GGUF, case + ext), os.path.join(self.dir, case + ext))

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def edit(self, case: str, change) -> None:
        with open(self.path(case + ".json"), encoding="utf-8") as f:
            exp = json.load(f)
        change(exp)
        with open(self.path(case + ".json"), "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(exp))

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_gguf_without_expectation(self) -> None:
        os.remove(self.path("alignment_64.json"))
        self.assert_problem("gguf/alignment_64.gguf: no expectation")

    def test_expectation_without_gguf(self) -> None:
        os.remove(self.path("err_offset_gap.gguf"))
        self.assert_problem("gguf/err_offset_gap.json: no .gguf file")

    def test_real_files_are_not_committed(self) -> None:
        write(self.path("real_ggml_vocab_aquila.gguf"), b"GGUF")
        self.assert_problem("real files are manifest entries")

    def test_wrong_error_kind(self) -> None:
        self.edit("err_offset_gap", lambda e: e.update(expect={"error": "MisalignedTensor", "tensor": "t1"}))
        self.assert_problem("the reference reader says {'error': 'NonContiguous', 'tensor': 't1'}")

    def test_wrong_error_context(self) -> None:
        self.edit("err_duplicate_key", lambda e: e["expect"].update(key="test.other"))
        self.assert_problem("expected {'error': 'DuplicateKey', 'key': 'test.other'}")

    def test_unknown_error_kind(self) -> None:
        self.edit("err_duplicate_key", lambda e: e.update(expect={"error": "Oops"}))
        self.assert_problem("expect must be")

    def test_ok_expectation_against_the_file(self) -> None:
        self.edit("alignment_64", lambda e: e["metadata"][2].update(value=8))
        self.assert_problem("metadata differs from the reference reader's view")
        self.edit("alignment_64", lambda e: (e["metadata"][2].update(value=7), e["tensors"][0].update(sha256="0" * 64)))
        self.assert_problem("tensors differs")

    def test_changed_file_bytes(self) -> None:
        with open(self.path("alignment_64.gguf"), "r+b") as f:
            f.seek(-1, os.SEEK_END)
            f.write(b"\x01")  # padding of the last tensor: still valid, same expectation
        self.assertEqual(check_fixtures.check(self.root), [])
        with open(self.path("alignment_64.gguf"), "r+b") as f:
            f.seek(4)
            f.write(struct.pack("<I", 4))
        self.assert_problem("expected ok, the reference reader says UnsupportedVersion")

    def test_ok_keys_only_for_ok(self) -> None:
        self.edit("err_offset_gap", lambda e: e.update(version=3))
        self.assert_problem("differ from the schema")

    def test_byte_range_must_follow_offset_and_type(self) -> None:
        self.edit("real_ggml_vocab_aquila", lambda e: e.update(data_offset=10))
        self.assert_problem("data_offset 10")

    def test_files_in_subdirectories(self) -> None:
        write(os.path.join(self.dir, "sub", "x.gguf"), b"")
        self.assert_problem("only <case>.gguf and <case>.json files belong directly in gguf/")


class LlmValidationTest(unittest.TestCase):
    """Copies one tiny model's committed fixtures (testing-strategy.md §3.13) and breaks them."""

    MODEL = "llama_gqa"
    CASES = ("torch_hf_kvf32", "torch_q4_k_m_kvf16", "llamacpp_q4_k_m")

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.llm = os.path.join(self.root, "llm")
        self.dir = os.path.join(self.llm, self.MODEL)
        os.makedirs(self.dir)
        for name in ("model.json",) + tuple(c + ext for c in self.CASES for ext in (".json", ".safetensors")):
            shutil.copy(os.path.join(LLM, self.MODEL, name), os.path.join(self.dir, name))
        self.suite = os.path.join(self.llm, "tiny.json")
        shutil.copy(os.path.join(LLM, "tiny.json"), self.suite)
        self.edit(self.suite, lambda d: d.update(models=[self.MODEL], tokenizers={},
                                                 llamacpp_libm=dict(d["llamacpp_libm"], models=[])))

    def edit(self, path: str, change) -> None:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(doc))

    def case(self, name: str) -> str:
        return os.path.join(self.dir, name + ".json")

    def assert_problem(self, text: str) -> None:
        problems = check_fixtures.check(self.root)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(check_fixtures.check(self.root), [])

    def test_committed_tree_is_clean(self) -> None:
        self.assertEqual(fixturelib.validate_llm_dir(LLM), [])

    def test_suite_is_required(self) -> None:
        os.remove(self.suite)
        self.assert_problem("tiny.json: missing")

    def test_model_json_is_required(self) -> None:
        os.remove(os.path.join(self.dir, "model.json"))
        self.assert_problem("model.json: missing")

    def test_unlisted_model(self) -> None:
        self.edit(self.suite, lambda d: d.update(models=["llama_mha", self.MODEL]))
        shutil.move(self.dir, os.path.join(self.llm, "other"))
        self.assert_problem("not a file of a model listed in tiny.json")

    def test_stray_file(self) -> None:
        write(os.path.join(self.dir, "notes.txt"), b"x")
        self.assert_problem("only model.json, config_<variant>.json and torch_*/llamacpp_* case pairs")

    def test_case_without_safetensors(self) -> None:
        os.remove(os.path.join(self.dir, "llamacpp_q4_k_m.safetensors"))
        self.assert_problem("no llamacpp_q4_k_m.safetensors next to it")

    def test_keys_in_order(self) -> None:
        def swap(d):
            items = list(d.items())
            items[1], items[2] = items[2], items[1]
            d.clear()
            d.update(items)
        self.edit(self.case("torch_hf_kvf32"), swap)
        self.assert_problem("keys must be exactly")

    def test_non_canonical_json(self) -> None:
        with open(self.case("torch_hf_kvf32"), "a", encoding="utf-8") as f:
            f.write("\n")
        self.assert_problem("canonical form")

    def test_case_name_follows_format_and_cache(self) -> None:
        self.edit(self.case("torch_hf_kvf32"), lambda d: d.update(kv_cache="f16"))
        self.assert_problem("must be known and match the case name")

    def test_tolerance_comes_from_the_suite(self) -> None:
        self.edit(self.case("torch_hf_kvf32"), lambda d: d["tolerance"].update(atol=1.0))
        self.assert_problem("differs from tiny.json's torch_tolerances")

    def test_rule_comes_from_the_suite(self) -> None:
        self.edit(self.case("llamacpp_q4_k_m"), lambda d: d["rule"].update(gap_threshold=0.0))
        self.assert_problem("rule must be one of tiny.json's llamacpp_rules")

    def test_n_prompt_matches_the_suite(self) -> None:
        self.edit(self.case("torch_hf_kvf32"), lambda d: d["prompts"][0].update(n_prompt=3))
        self.assert_problem("n_prompt 3 but tiny.json has")

    def test_prompts_in_suite_order(self) -> None:
        self.edit(self.case("llamacpp_q4_k_m"), lambda d: d["prompts"].reverse())
        self.assert_problem("prompts must list tiny.json's prompts in order")

    def test_tensors_against_header(self) -> None:
        self.edit(self.case("torch_hf_kvf32"), lambda d: d["tensors"][0]["shape"].__setitem__(0, 1))
        self.assert_problem("tensors do not match the header")

    def test_logits_shape_follows_prompt_and_n_predict(self) -> None:
        self.edit(self.suite, lambda d: d.update(n_predict=31))
        self.assert_problem("logits must be F32")

    def test_robust_tokens_range(self) -> None:
        self.edit(self.case("llamacpp_q4_k_m"), lambda d: d["prompts"][0].update(robust_tokens=99))
        self.assert_problem("robust_tokens must be 0..n_predict")

    def test_prompt_ids_in_vocabulary(self) -> None:
        self.edit(self.suite, lambda d: d["prompts"][0]["ids"].append(512))
        self.assert_problem("ids in the vocabulary")

    def test_libm_models_are_suite_models(self) -> None:
        self.edit(self.suite, lambda d: d["llamacpp_libm"].update(models=["nope"]))
        self.assert_problem("llamacpp_libm must be")


class LlmV2ValidationTest(LlmValidationTest):
    """The same for a model of fixtures-llm-tiny-v2 (#152-#154): its own tokenizer's prompt ids in
    `tokenizers`, its logits width from model.json (Phi-3's padded vocabulary), its config variants."""

    MODEL = "phi3_fused"
    CASES = ("torch_hf_kvf32", "torch_q4_k_m_kvf16", "llamacpp_q4_k_m")
    VARIANTS = ("config_longrope.json", "config_su.json")

    def setUp(self) -> None:
        super().setUp()
        for name in self.VARIANTS:
            shutil.copy(os.path.join(LLM, self.MODEL, name), os.path.join(self.dir, name))
        with open(os.path.join(LLM, "tiny.json"), encoding="utf-8") as f:
            toks = {k: dict(v, models=[self.MODEL]) for k, v in json.load(f)["tokenizers"].items() if self.MODEL in v["models"]}
        self.edit(self.suite, lambda d: d.update(tokenizers=toks))

    def tokenizer(self, d: dict) -> dict:
        return next(iter(d["tokenizers"].values()))

    def test_n_prompt_matches_the_model_tokenizer(self) -> None:
        self.edit(self.suite, lambda d: self.tokenizer(d)["prompt_ids"]["short"].append(5))
        self.assert_problem("ids for phi3_fused")

    def test_tokenizer_models_are_suite_models(self) -> None:
        self.edit(self.suite, lambda d: self.tokenizer(d).update(models=["nope"]))
        self.assert_problem("must be models of the suite")

    def test_tokenizer_prompt_ids_in_its_vocabulary(self) -> None:
        self.edit(self.suite, lambda d: self.tokenizer(d)["prompt_ids"]["short"].append(10**6))
        self.assert_problem("prompt_ids must give every prompt")

    def test_logits_width_from_model_json(self) -> None:
        self.edit(os.path.join(self.dir, "model.json"), lambda d: d["config"].update(vocab_size=512))
        self.assert_problem("logits must be F32")

    def test_config_variant_is_canonical(self) -> None:
        with open(os.path.join(self.dir, self.VARIANTS[0]), "a", encoding="utf-8") as f:
            f.write("\n")
        self.assert_problem("canonical form")

    def test_config_variant_is_a_config(self) -> None:
        self.edit(os.path.join(self.dir, self.VARIANTS[1]), lambda d: d.pop("model_type"))
        self.assert_problem("an HF config variant must be")

    def test_prompt_ids_in_vocabulary(self) -> None:
        self.skipTest("the suite tokenizer's ids do not apply to this model (test_tokenizer_prompt_ids_in_its_vocabulary)")


@unittest.skipUnless(os.path.isdir(LLAMA3_8B), "committed Llama-3-8B exit reference not present")
class Llama3ExitReferenceTest(unittest.TestCase):
    """Copies the committed fixtures/small/llama3_8b/ (testing-strategy.md §3.16) and breaks it."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dir = os.path.join(self.root, "llama3_8b")
        shutil.copytree(LLAMA3_8B, self.dir)
        self.suite = os.path.join(self.dir, "suite.json")
        with open(self.suite, encoding="utf-8") as f:
            self.first = json.load(f)["selected"][0]

    def edit(self, path: str, change) -> None:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        change(doc)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(fixturelib.canonical_json(doc))

    def problems(self) -> list[str]:
        return fixturelib.validate_llama3_8b_dir(self.dir)

    def assert_problem(self, text: str) -> None:
        problems = self.problems()
        self.assertTrue(any(text in p for p in problems), problems)

    def test_copy_is_clean(self) -> None:
        self.assertEqual(self.problems(), [])

    def test_threshold_follows_its_rule(self) -> None:
        self.edit(self.suite, lambda d: d["threshold"].update(value=0.8))
        self.assert_problem("is not 2 x")

    def test_selection_follows_the_rule(self) -> None:
        def swap(d):
            d["selected"] = list(reversed(d["selected"]))
        self.edit(self.suite, swap)
        self.assert_problem("selected must be the first 3 passing candidates")

    def test_a_failing_candidate_cannot_be_selected(self) -> None:
        def lower(d):
            for c in d["candidates"]:
                if c["name"] == self.first:
                    c["min_gap"] = 0.1
        self.edit(self.suite, lower)
        self.assert_problem("2 candidates pass the selection rule, 3 are needed")

    def test_eog_steps_follow_the_tokens(self) -> None:
        self.edit(self.suite, lambda d: d["candidates"][0].update(eog_steps=[3]))
        self.assert_problem("eog_steps do not match")

    def test_case_ids_must_be_the_suites(self) -> None:
        self.edit(os.path.join(self.dir, self.first + ".json"), lambda d: d.update(ids=d["ids"][:-1]))
        self.assert_problem("text, ids and n_prompt must be the suite's")

    def test_clear_ranks_follow_the_margins(self) -> None:
        self.edit(os.path.join(self.dir, self.first + ".json"), lambda d: d.update(clear_ranks=[1, 2, 3, 4, 5]))
        self.assert_problem("clear_ranks must be")

    def test_f64_case_needs_the_suites_bound(self) -> None:
        self.edit(os.path.join(self.dir, self.first + "_f64.json"), lambda d: d.update(cosine_min=0.99))
        self.assert_problem("cosine_min must be the suite's")

    def test_missing_f64_case(self) -> None:
        os.remove(os.path.join(self.dir, self.first + "_f64.safetensors"))
        self.assert_problem("the selected prompt needs")

    def test_unexpected_file(self) -> None:
        write(os.path.join(self.dir, "extra.json"), b"{}\n")
        self.assert_problem("extra.json: only suite.json")


if __name__ == "__main__":
    unittest.main()
