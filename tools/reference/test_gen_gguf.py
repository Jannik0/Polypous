#!/usr/bin/env python3
"""Tests for gen_gguf.py and the GGUF parts of ggmllib.py (docs/testing-strategy.md §3.12).

Run with: python -m unittest discover -s tools/reference -v

The byte-level writer, the reference reader, the malformed cases, the byte-written valid cases and
the committed files run with the standard library only (in CI). `GgufPyTest` needs numpy and gguf at
the pinned versions and is skipped without them; its generator check also needs the real files in
fixtures/cache/ (fetch_fixtures.py).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_gguf  # noqa: E402
import ggmllib as g  # noqa: E402
from ggmllib import ARRAY, STRING, UINT8, UINT32, Array, Float  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
COMMITTED = os.path.join(REPO, "fixtures", "small", "gguf")


def kind_of(data: bytes) -> dict | str:
    try:
        g.read_gguf(data)
    except g.GgufError as e:
        return e.expect()
    return "ok"


def minimal(kvs: list, tensors: list | None = None, **kw) -> bytes:
    return g.build_gguf([gen_gguf.ARCH] + kvs, tensors or [], **kw)


class ByteWriterTest(unittest.TestCase):
    def test_string_and_kv_encoding(self) -> None:
        self.assertEqual(g.encode_string("ab"), b"\x02\x00\x00\x00\x00\x00\x00\x00ab")
        self.assertEqual(g.encode_kv("k", UINT32, 7), g.encode_string("k") + b"\x04\x00\x00\x00\x07\x00\x00\x00")
        arr = g.encode_value(ARRAY, Array(UINT8, (1, 2)))
        self.assertEqual(arr, struct.pack("<IQ", UINT8, 2) + b"\x01\x02")
        self.assertEqual(g.encode_value(g.FLOAT32, Float(0x7FC00001, 32)), b"\x01\x00\xc0\x7f")

    def test_tensor_info_has_ne_innermost_first(self) -> None:
        info = g.encode_tensor_info("t", [4, 3], 0, 64)
        self.assertEqual(info, g.encode_string("t") + struct.pack("<IQQIQ", 2, 4, 3, 0, 64))

    def test_layout_and_padding(self) -> None:
        t = [gen_gguf.tensor("x", "a", "F32", [3]), gen_gguf.tensor("x", "b", "F16", [5])]
        data = minimal([], t)
        f = g.read_gguf(data)
        self.assertEqual(f.data_offset % 32, 0)
        self.assertEqual([i.offset for i in f.tensors], [0, 32])
        self.assertEqual(len(data), f.data_offset + 64)  # the last tensor is padded too
        unpadded = minimal([], t, pad_last=False)
        self.assertEqual(len(unpadded), f.data_offset + 32 + 10)

    def test_tensorless_header_padding(self) -> None:
        padded, bare = minimal([]), minimal([], pad_header=False)
        self.assertEqual(len(padded) % 32, 0)
        self.assertEqual(g.read_gguf(bare).data_offset, len(bare))
        self.assertEqual(g.read_gguf(padded).data_offset, len(bare))  # data_offset = header_end without tensors

    def test_wrong_data_length_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            g.build_gguf([], [g.TensorSpec("t", 0, [4], b"\x00" * 15)])


class ReaderRulesTest(unittest.TestCase):
    """Boundaries of formats.md §2.4 beyond the committed files."""

    def test_version_rules(self) -> None:
        base = minimal([])
        for v, want in ((0, "UnsupportedVersion"), (1, "UnsupportedVersion"), (4, "UnsupportedVersion"),
                        (0x00030000, "BigEndian"), (0x03000000, "BigEndian"), (0x00010002, "UnsupportedVersion")):
            data = base[:4] + struct.pack("<I", v) + base[8:]
            self.assertEqual(kind_of(data), {"error": want}, hex(v))
        self.assertEqual(kind_of(base[:4] + struct.pack("<I", 2) + base[8:]), "ok")

    def test_limits_are_inclusive(self) -> None:
        self.assertEqual(kind_of(minimal([("k" * g.MAX_KEY_LEN, UINT32, 1)])), "ok")
        self.assertEqual(kind_of(minimal([], [gen_gguf.tensor("x", "t" * 63, "F32", [1])])), "ok")
        self.assertEqual(kind_of(minimal([], [gen_gguf.tensor("x", "t", "F32", [1, 1, 1, 1])])), "ok")
        for a in (1, 2, 2**20):
            self.assertEqual(kind_of(minimal([("general.alignment", UINT32, a)], alignment=a)), "ok", a)

    def test_count_at_the_limit_but_beyond_the_file(self) -> None:
        data = g.MAGIC + struct.pack("<IQQ", 3, g.MAX_TENSORS, 0)
        self.assertEqual(kind_of(data), {"error": "UnexpectedEof"})
        data = g.MAGIC + struct.pack("<IQQ", 3, 0, g.MAX_METADATA)
        self.assertEqual(kind_of(data), {"error": "UnexpectedEof"})

    def test_array_at_the_limit_but_beyond_the_file(self) -> None:
        kv = g.encode_string("a") + struct.pack("<IIQ", ARRAY, UINT8, g.MAX_ARRAY_LEN)
        data = g.MAGIC + struct.pack("<IQQ", 3, 0, 1) + kv
        self.assertEqual(kind_of(data), {"error": "UnexpectedEof", "key": "a"})

    def test_split_count(self) -> None:
        self.assertEqual(kind_of(minimal([("split.count", g.INT64, 0)])), "ok")
        self.assertEqual(kind_of(minimal([("split.count", g.INT8, -1)])), "ok")
        self.assertEqual(kind_of(minimal([("split.count", UINT32, 2)])), {"error": "SplitFile", "key": "split.count"})

    def test_values_decode_exactly(self) -> None:
        kvs = [("f", g.FLOAT32, Float(0x80000000, 32)), ("s", STRING, "€"), ("e", ARRAY, Array(STRING, ()))]
        f = g.read_gguf(minimal(kvs))
        self.assertEqual(f.metadata[1:], kvs)
        body = g.expectation_body(f, b"")
        self.assertEqual(body["metadata"][1]["value"], "0x80000000")
        self.assertEqual(body["metadata"][3]["value"], {"element_type": "STRING", "len": 0, "values": []})

    def test_ends_only(self) -> None:
        v = Array(g.UINT64, (1, 2, 3))
        self.assertEqual(g.json_value(ARRAY, v, ends_only=True)["values"], ["1", "3"])
        self.assertEqual(g.json_value(ARRAY, Array(UINT8, (5,)), ends_only=True)["values"], [5])


class CasesTest(unittest.TestCase):
    def test_every_malformed_case_fails_as_expected(self) -> None:
        cases = gen_gguf.error_cases()
        for c in cases:
            with self.subTest(c.name):
                self.assertEqual(kind_of(c.data), c.expect)
                self.assertTrue(c.name.startswith("err_"))
        kinds = {c.expect["error"] for c in cases}
        # Every error kind of formats.md §2.4 has at least one file.
        self.assertEqual(sorted(set(g.ERROR_KINDS) - kinds), [])

    def test_malformed_files_are_small(self) -> None:
        for c in gen_gguf.error_cases():
            self.assertLess(len(c.data), 1024, c.name)

    def test_byte_written_valid_cases_read_back_as_defined(self) -> None:
        for c in gen_gguf.valid_cases():
            with self.subTest(c.name):
                data = c.build()
                f = g.read_gguf(data)
                gen_gguf.check_against_definition(c, f, data)

    def test_all_ggml_types_covers_every_known_type(self) -> None:
        c = next(c for c in gen_gguf.valid_cases() if c.name == "all_ggml_types")
        self.assertEqual(sorted(t.type_id for t in c.tensors), sorted(g.GGML_TYPES))

    def test_all_value_types_covers_every_value_type(self) -> None:
        kvs = gen_gguf.all_value_kvs()
        self.assertEqual({t for _, t, _ in kvs}, set(range(13)))
        self.assertEqual({v.element_type for _, t, v in kvs if t == ARRAY}, set(range(13)) - {ARRAY})


@unittest.skipUnless(os.path.isdir(COMMITTED), "committed GGUF files not present")
class CommittedFilesTest(unittest.TestCase):
    """The committed files are what the standard-library parts of the generator produce."""

    def read(self, name: str) -> bytes:
        with open(os.path.join(COMMITTED, name), "rb") as f:
            return f.read()

    def test_malformed_files_match_the_generator(self) -> None:
        for c in gen_gguf.error_cases():
            with self.subTest(c.name):
                self.assertEqual(self.read(c.name + ".gguf"), c.data)
                exp = json.loads(self.read(c.name + ".json"))
                self.assertEqual((exp["description"], exp["expect"]), (c.description, c.expect))

    def test_valid_files_match_the_byte_writer(self) -> None:
        for c in gen_gguf.valid_cases():
            with self.subTest(c.name):
                self.assertEqual(self.read(c.name + ".gguf"), c.build())

    def test_expectations_agree_with_the_reference_reader(self) -> None:
        names = sorted(n for n in os.listdir(COMMITTED) if n.endswith(".json"))
        self.assertTrue(names)
        for n in names:
            stem = n[:-5]
            gguf_path = None if stem.startswith(g.REAL_PREFIX) else os.path.join(COMMITTED, stem + ".gguf")
            self.assertEqual(g.gguf_expectation_problems(os.path.join(COMMITTED, n), gguf_path), [], n)

    def test_every_case_is_committed(self) -> None:
        want = {c.name for c in gen_gguf.valid_cases()} | {c.name for c in gen_gguf.error_cases()}
        want |= {gen_gguf.real_case_name(e) for e in gen_gguf.REAL_FILES}
        have = {os.path.splitext(n)[0] for n in os.listdir(COMMITTED)}
        self.assertEqual(have, want)


try:
    HAVE_GGUF = gen_gguf.IMPORT_ERROR is None and not gen_gguf.version_problems()
except Exception:  # noqa: BLE001 - any import or version problem means: skip
    HAVE_GGUF = False


@unittest.skipUnless(HAVE_GGUF, "needs numpy and gguf at the pinned versions (requirements.txt)")
class GgufPyTest(unittest.TestCase):
    def test_byte_writer_matches_gguf_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for c in gen_gguf.valid_cases():
                if c.writer != "gguf":
                    continue
                with self.subTest(c.name):
                    self.assertEqual(gen_gguf.write_with_gguf_py(c, os.path.join(tmp, c.name + ".gguf")), c.build())

    def test_gguf_reader_agrees_with_the_reference_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for c in gen_gguf.valid_cases():
                if not c.gguf_reader:
                    continue
                with self.subTest(c.name):
                    data = c.build()
                    path = os.path.join(tmp, c.name + ".gguf")
                    with open(path, "wb") as f:
                        f.write(data)
                    self.assertEqual(g.expectation_body(gen_gguf.reader_view(path), data),
                                     g.expectation_body(g.read_gguf(data), data))

    @unittest.skipUnless(all(os.path.isfile(os.path.join(gen_gguf.DEFAULT_CACHE, "gguf", e + ".gguf")) for e in gen_gguf.REAL_FILES),
                         "the real files are not in fixtures/cache/ (fetch_fixtures.py)")
    def test_check_matches_the_committed_files(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = gen_gguf.main(["--check"])
        self.assertEqual(code, 0, err.getvalue())


if __name__ == "__main__":
    unittest.main()
