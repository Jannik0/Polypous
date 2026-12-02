#!/usr/bin/env python3
"""Generates the GGUF reader test files in fixtures/small/gguf/.

    python tools/reference/gen_gguf.py            # regenerate fixtures/small/gguf/
    python tools/reference/gen_gguf.py --check    # fail if the committed files differ

Cases and the expectation schema (version 1): docs/testing-strategy.md §3.12. The format and the
validation rules: docs/specs/formats.md §2.

- **Valid files** (`expect: "ok"`) are written with gguf-py 0.19.0's `GGUFWriter` where it can write
  them. For each of those, the generator also writes the file with its own byte-level writer
  (`ggmllib.build_gguf`) and stops unless the bytes are identical, so the byte-level writer is checked
  against gguf-py. Files gguf-py can't write (version 2, empty arrays, a tensor-less file that ends at
  its header, trailing bytes, the types gguf-py 0.19.0 doesn't know) come from the byte-level writer.
- Every valid file is read back three ways, which must agree: with gguf-py's `GGUFReader` (except
  `all_ggml_types`, which it can't read: ids 42 and 43 are unknown to it and it gives `Q8_1` 40 bytes
  per block instead of ggml's 36), with `ggmllib.read_gguf` (a reader written from formats.md §2.4),
  and against the case's own definition. The expectation is the result.
- **Malformed files** (`err_*`) are built byte by byte, standard library only, each violating one rule
  of formats.md §2.4; `ggmllib.read_gguf` must report exactly the expected error kind and context.
- **Real files** (`real_*.json`, no `.gguf` next to them): expectations of llama.cpp's vocabulary files
  at the reference commit, from gguf-py's reader (arrays: length, first and last element). The files
  are manifest entries (`fixtures/manifest.json`, fetched with `fetch_fixtures.py`).

Data bytes come from SHA-256 in counter mode, seeded by the case name (`det_bytes`), so the files can
be built and tested with the standard library. Needs numpy and gguf at the pinned versions.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import os
import platform
import shutil
import struct
import sys
import tempfile
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixturelib  # noqa: E402
import ggmllib as g  # noqa: E402
from ggmllib import (  # noqa: E402
    ARRAY, BOOL, FLOAT32, FLOAT64, INT8, INT16, INT32, INT64, STRING, UINT8, UINT16, UINT32, UINT64,
    Array, Float, TensorSpec,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "gguf")
DEFAULT_CACHE = os.path.join(REPO, "fixtures", "cache")
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
GENERATOR = "tools/reference/gen_gguf.py"
PYTHON = "3.14"
PACKAGES = ("numpy", "gguf")
ARCH = ("general.architecture", STRING, "test")

try:
    import gguf
    import numpy as np
    from gguf import GGUFReader, GGUFWriter
except ImportError as e:  # pragma: no cover - depends on the environment
    gguf = np = GGUFReader = GGUFWriter = None  # type: ignore[assignment]
    IMPORT_ERROR: ImportError | None = e
else:
    IMPORT_ERROR = None


def det_bytes(label: str, n: int) -> bytes:
    """`n` deterministic pseudo-random bytes: SHA-256 of `label` and a counter."""
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hashlib.sha256(f"{label}/{i}".encode()).digest()
        i += 1
    return bytes(out[:n])


def tensor(case: str, name: str, type_name: str, ne: list[int]) -> TensorSpec:
    """A tensor of random bytes of the right size for its type and `ne`."""
    tid = g.GGML_IDS[type_name]
    return TensorSpec(name, tid, ne, det_bytes(f"{case}/{name}", g.tensor_nbytes(tid, ne)))


def f32(x: float) -> Float:
    return Float.f32(x)


def f64(x: float) -> Float:
    return Float.f64(x)


def arr(etype: int, values: list[Any]) -> Array:
    return Array(etype, tuple(values))


# ---------------------------------------------------------------------------------------------
# Valid cases.


@dataclasses.dataclass
class ValidCase:
    name: str
    description: str
    kvs: list[tuple[str, int, Any]]
    tensors: list[TensorSpec]
    writer: str  # "gguf" (GGUFWriter, cross-checked with the byte writer) or "bytes"
    version: int = 3
    alignment: int = g.DEFAULT_ALIGNMENT
    pad_header: bool = True
    trailing: bytes = b""
    gguf_reader: bool = True  # whether gguf-py's GGUFReader can read it back
    why_bytes: str = ""

    def build(self) -> bytes:
        return g.build_gguf(self.kvs, self.tensors, version=self.version, alignment=self.alignment,
                            pad_header=self.pad_header, trailing=self.trailing)


NAN32, NAN64 = Float(0x7FC00000, 32), Float(0x7FF8000000000000, 64)


def all_value_kvs() -> list[tuple[str, int, Any]]:
    """One key of every value type, one array of every element type (two of them empty), the integer
    extremes, ±0, ±inf and NaN floats, an empty string and multi-byte UTF-8 (formats.md §2.3)."""
    utf8 = "Grüße, 世界 😀 é́"
    return [
        ARCH,
        ("test.uint8", UINT8, 255),
        ("test.int8", INT8, -128),
        ("test.uint16", UINT16, 65535),
        ("test.int16", INT16, -32768),
        ("test.uint32", UINT32, 4294967295),
        ("test.int32", INT32, -2147483648),
        ("test.float32", FLOAT32, f32(-0.0)),
        ("test.bool", BOOL, True),
        ("test.string", STRING, utf8),
        ("test.empty_string", STRING, ""),
        ("test.uint64", UINT64, 2**64 - 1),
        ("test.int64", INT64, -(2**63)),
        ("test.float64", FLOAT64, f64(float("inf"))),
        ("test.array.uint8", ARRAY, arr(UINT8, [0, 1, 127, 128, 255])),
        ("test.array.int8", ARRAY, arr(INT8, [-128, -1, 0, 1, 127])),
        ("test.array.uint16", ARRAY, arr(UINT16, [0, 1, 65535])),
        ("test.array.int16", ARRAY, arr(INT16, [-32768, -1, 0, 32767])),
        ("test.array.uint32", ARRAY, arr(UINT32, [0, 1, 4294967295])),
        ("test.array.int32", ARRAY, arr(INT32, [-2147483648, -1, 0, 2147483647])),
        ("test.array.float32", ARRAY, arr(FLOAT32, [f32(0.0), f32(-0.0), f32(float("inf")), f32(float("-inf")), NAN32,
                                                    f32(1.5), f32(-3.4028234663852886e38), f32(2.0**-149)])),
        ("test.array.bool", ARRAY, arr(BOOL, [True, False, False, True])),
        ("test.array.string", ARRAY, arr(STRING, ["", "a", utf8, "x" * 300])),
        ("test.array.uint64", ARRAY, arr(UINT64, [0, 1, 2**63, 2**64 - 1])),
        ("test.array.int64", ARRAY, arr(INT64, [-(2**63), -1, 0, 2**63 - 1])),
        ("test.array.float64", ARRAY, arr(FLOAT64, [f64(0.0), f64(-0.0), f64(float("inf")), f64(float("-inf")), NAN64,
                                                    f64(0.1), f64(5e-324)])),
        ("test.array.empty_uint32", ARRAY, arr(UINT32, [])),
        ("test.array.empty_string", ARRAY, arr(STRING, [])),
    ]


NAME_63 = "blk.0." + "é" * 25 + "_weight"  # 63 bytes of UTF-8: the longest valid tensor name
assert len(NAME_63.encode()) == g.MAX_TENSOR_NAME


def tokenizer_kvs(case: str) -> list[tuple[str, int, Any]]:
    """A tokenizer the way converters store one (pipelines.md §2.3.1), as plain values."""
    rnd = det_bytes(case, 40_000)
    alphabet = "abcdefghijklmnopqrstuvwxyzĠüé€字😀"
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    types = [2, 3, 3] + [6] * 256
    k = 0
    while len(tokens) < 3000:
        n = 1 + rnd[k] % 7
        word = "".join(alphabet[rnd[k + 1 + j] % len(alphabet)] for j in range(n)) + f"{len(tokens)}"
        tokens.append(word)
        types.append(1)
        k += 8
    scores = [f32(-0.25 * i) for i in range(len(tokens))]
    merges = [f"{tokens[259 + (i * 7) % 2700]} {tokens[259 + (i * 13) % 2700]}" for i in range(2000)]
    template = ("{% for message in messages %}{{ '<|' + message['role'] + '|>\\n' + message['content'] + '<|end|>\\n' }}"
                "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}")
    return [
        ARCH,
        ("tokenizer.ggml.model", STRING, "gpt2"),
        ("tokenizer.ggml.tokens", ARRAY, arr(STRING, tokens)),
        ("tokenizer.ggml.token_type", ARRAY, arr(INT32, types)),
        ("tokenizer.ggml.scores", ARRAY, arr(FLOAT32, scores)),
        ("tokenizer.ggml.merges", ARRAY, arr(STRING, merges)),
        ("tokenizer.ggml.bos_token_id", UINT32, 1),
        ("tokenizer.ggml.eos_token_id", UINT32, 2),
        ("tokenizer.chat_template", STRING, template),
    ]


def small_tensors(case: str) -> list[TensorSpec]:
    return [
        tensor(case, "token_embd.weight", "F32", [4, 3]),
        tensor(case, "blk.0.attn_q.weight", "F16", [8, 2]),
        tensor(case, "blk.0.ffn_down.weight", "Q8_0", [32, 2]),
    ]


def valid_cases() -> list[ValidCase]:
    cases = []
    for version in (3, 2):
        name = f"all_value_types_v{version}"
        cases.append(ValidCase(
            name,
            f"Version {version}: one key of every value type and one array of every element type (formats.md §2.3), "
            "including two empty arrays, an empty string, multi-byte UTF-8, the integer extremes, and ±0, ±inf and "
            "NaN floats (f32 and f64, a subnormal in each); three small tensors, one with a 63-byte name",
            all_value_kvs(), small_tensors(name) + [tensor(name, NAME_63, "F32", [2])], "bytes", version=version,
            why_bytes="gguf-py's writer refuses empty arrays" + (" and writes only version 3" if version == 2 else "")))
    name = "all_ggml_types"
    known = sorted(g.GGML_TYPES)
    cases.append(ValidCase(
        name,
        "One tensor of every known ggml type of formats.md §2.2 (ne = [B, 2]: two rows of one block of random bytes), "
        "so every block geometry and every padded offset is checked",
        [ARCH],
        [tensor(name, f"t{tid:02d}_{g.GGML_TYPES[tid][0].lower()}", g.GGML_TYPES[tid][0], [g.GGML_TYPES[tid][1], 2]) for tid in known],
        "bytes", gguf_reader=False,
        why_bytes="gguf-py 0.19.0 doesn't know Q2_0 and F8_E4M3 and gives Q8_1 40 bytes per block (ggml: 36)"))
    for a in (1, 64, 4096):
        name = f"alignment_{a}"
        ts = [tensor(name, "a", "F32", [3]), tensor(name, "b", "F16", [5]), tensor(name, "c", "Q8_0", [32]),
              tensor(name, "d", "I8", [7]), tensor(name, "e", "Q4_K", [256])]
        cases.append(ValidCase(
            name, f"general.alignment = {a} (UINT32): the data section and every tensor start on a multiple of {a}",
            [ARCH, ("general.alignment", UINT32, a), ("test.value", UINT32, 7)], ts, "gguf", alignment=a))
    name = "no_tensors"
    cases.append(ValidCase(
        name, "No tensors, and the file ends at header_end without padding, as llama.cpp's vocabulary files do: "
        "data_offset = header_end", [ARCH, ("test.value", UINT32, 7), ("test.text", STRING, "abc")], [], "bytes",
        pad_header=False, why_bytes="gguf-py's writer pads a tensor-less header to the alignment"))
    name = "zero_elements"
    cases.append(ValidCase(
        name, "Tensors with a dim of 0 (nbytes 0): the next tensor starts at the same offset, also at the end",
        [ARCH], [tensor(name, "empty_first", "F32", [4, 0]), tensor(name, "data", "F32", [4, 2]),
                 tensor(name, "empty_q8_0", "Q8_0", [32, 0]), tensor(name, "after", "F16", [3]),
                 tensor(name, "empty_last", "F32", [0])], "gguf"))
    name = "rank0_and_rank4"
    cases.append(ValidCase(
        name, "n_dims 0 (shape [], one element) and n_dims 4 (shape = reverse(ne))", [ARCH],
        [tensor(name, "scalar", "F32", []), tensor(name, "rank4", "F16", [4, 3, 1, 2]),
         tensor(name, "rank4_q8_0", "Q8_0", [64, 1, 2, 3]), tensor(name, "scalar_i32", "I32", [])], "gguf"))
    name = "trailing_bytes"
    cases.append(ValidCase(
        name, "100 bytes after the last tensor's padded data (allowed and ignored, formats.md §2.4)",
        [ARCH, ("test.value", UINT32, 7)], small_tensors(name), "bytes", trailing=det_bytes(name + "/trailing", 100),
        why_bytes="gguf-py's writer writes no trailing bytes"))
    name = "split_count_1"
    cases.append(ValidCase(
        name, "split.count = 1 (UINT16, as gguf-split writes it): a file that is its own only shard (rule 13)",
        [ARCH, ("split.no", UINT16, 0), ("split.count", UINT16, 1), ("split.tensors.count", INT32, 3)],
        small_tensors(name), "gguf"))
    name = "tokenizer_like"
    cases.append(ValidCase(
        name, "A tokenizer as plain values: tokenizer.ggml.tokens (3,000 strings, multi-byte UTF-8), token_type, "
        "scores and merges (2,000) arrays and a tokenizer.chat_template string; no tensors (gguf-py pads the header)",
        tokenizer_kvs(name), [], "gguf"))
    return cases


# ---------------------------------------------------------------------------------------------
# Malformed cases (standard library only).


@dataclasses.dataclass
class ErrorCase:
    name: str
    description: str
    data: bytes
    expect: dict[str, Any]


PADDING_KV = ("test.padding", STRING, "p" * 200)
BASE_KVS = [ARCH, PADDING_KV, ("test.value", UINT32, 7)]


def base_tensors(case: str) -> list[TensorSpec]:
    return [tensor(case, "t0", "F32", [4, 2]), tensor(case, "t1", "Q8_0", [32, 1])]


def header(n_tensors: int, n_kv: int, version: int = 3) -> bytes:
    return g.MAGIC + struct.pack("<IQQ", version, n_tensors, n_kv)


def kvs_bytes(kvs: list[tuple[str, int, Any]]) -> bytes:
    return b"".join(g.encode_kv(k, t, v) for k, t, v in kvs)


def file_with(case: str, kvs_raw: bytes, n_kv: int, infos_raw: bytes | None = None, n_tensors: int | None = None,
              data: bytes | None = None, alignment: int = 32) -> bytes:
    """A file from raw sections. Without `infos_raw`, the base tensors with their packed offsets."""
    ts = base_tensors(case)
    if infos_raw is None:
        infos_raw = b"".join(g.encode_tensor_info(t.name, t.ne, t.type_id, off) for t, off in zip(ts, (0, 32)))
        n_tensors = len(ts)
    head = header(n_tensors or 0, n_kv) + kvs_raw + infos_raw
    if data is None:
        data = ts[0].data + bytes(32 - len(ts[0].data)) + ts[1].data + bytes(64 - len(ts[1].data))
    return head + bytes(g.round_up(len(head), alignment) - len(head)) + data


def kv_case(name: str, description: str, extra: bytes, expect: dict[str, Any], n_extra: int = 1) -> ErrorCase:
    """The base file with raw key-value bytes appended to its metadata."""
    return ErrorCase(name, description, file_with(name, kvs_bytes(BASE_KVS) + extra, len(BASE_KVS) + n_extra), expect)


def info_case(name: str, description: str, infos: list[bytes], expect: dict[str, Any], trailing: int = 0) -> ErrorCase:
    """The base metadata with raw tensor infos; data for two tensors and `trailing` zero bytes."""
    ts = base_tensors(name)
    data = ts[0].data + bytes(32 - len(ts[0].data)) + ts[1].data + bytes(64 - len(ts[1].data) + trailing)
    return ErrorCase(name, description, file_with(name, kvs_bytes(BASE_KVS), len(BASE_KVS), b"".join(infos), len(infos), data), expect)


def ti(name: str | bytes, ne: list[int], type_id: int, offset: int) -> bytes:
    return g.encode_tensor_info(name, ne, type_id, offset)


def err(kind: str, key: str | None = None, tensor: str | None = None) -> dict[str, Any]:
    e: dict[str, Any] = {"error": kind}
    if key is not None:
        e["key"] = key
    if tensor is not None:
        e["tensor"] = tensor
    return e


def raw_kv(key: bytes, vtype: int, value_bytes: bytes) -> bytes:
    return g.encode_string(key) + struct.pack("<I", vtype) + value_bytes


def truncated(name: str, description: str, marker: bytes, cut: int, expect: dict[str, Any]) -> ErrorCase:
    """The valid base file cut `cut` bytes after the first occurrence of `marker`."""
    base = file_with(name, kvs_bytes(BASE_KVS), len(BASE_KVS))
    at = base.index(marker) + cut
    return ErrorCase(name, description, base[:at], expect)


def error_cases() -> list[ErrorCase]:
    F32_ID, Q8_0_ID, Q4_K_ID, I64_ID = (g.GGML_IDS[n] for n in ("F32", "Q8_0", "Q4_K", "I64"))
    base = file_with("err_base", kvs_bytes(BASE_KVS), len(BASE_KVS))
    t0_ok = ti("t0", [4, 2], F32_ID, 0)
    t1_ok = ti("t1", [32, 1], Q8_0_ID, 32)
    cases = [
        # Rule 1
        ErrorCase("err_empty_file", "An empty file (rule 1)", b"", err("FileTooSmall")),
        ErrorCase("err_file_too_small", "The first 23 bytes of a valid file: one byte short of the header (rule 1)",
                  base[:23], err("FileTooSmall")),
        # Rule 2
        ErrorCase("err_magic", "The magic is GGJT instead of GGUF (rule 2)", b"GGJT" + base[4:], err("InvalidMagic")),
    ]
    # Rule 3
    for v in (0, 1, 4):
        cases.append(ErrorCase(f"err_version_{v}", f"Version {v} (rule 3)", base[:4] + struct.pack("<I", v) + base[8:],
                               err("UnsupportedVersion")))
    be = g.MAGIC + struct.pack(">IQQ", 3, 0, 2)
    be += struct.pack(">Q", 20) + b"general.architecture" + struct.pack(">IQ", STRING, 4) + b"test"
    be += struct.pack(">Q", 10) + b"test.value" + struct.pack(">II", UINT32, 7)
    cases.append(ErrorCase("err_big_endian", "A big-endian version-3 file (every field byte-swapped): the version "
                           "reads as 0x03000000 (rule 3)", be, err("BigEndian")))
    # Rule 4
    cases += [
        ErrorCase("err_too_many_tensors", f"tensor_count {g.MAX_TENSORS + 1}, one above MAX_TENSORS, in a small file (rule 4)",
                  header(g.MAX_TENSORS + 1, 1) + kvs_bytes([ARCH]), err("TooManyTensors")),
        ErrorCase("err_too_many_metadata", f"metadata_kv_count {g.MAX_METADATA + 1}, one above MAX_METADATA, in a small file (rule 4)",
                  header(0, g.MAX_METADATA + 1) + kvs_bytes([ARCH]), err("TooManyMetadata")),
        ErrorCase("err_tensor_count_beyond_file", "tensor_count 1000 (within the limit) in a file too short for 1000 "
                  "tensor infos of 24 bytes (rule 4)", header(1000, 1) + kvs_bytes([ARCH]) + t0_ok, err("UnexpectedEof")),
        ErrorCase("err_metadata_count_beyond_file", "metadata_kv_count 1000 (within the limit) in a file too short for "
                  "1000 pairs of 14 bytes (rule 4)", header(0, 1000) + kvs_bytes([ARCH]), err("UnexpectedEof")),
    ]
    # Rule 5: truncation inside each section
    cases += [
        truncated("err_eof_in_key", "Truncated inside the key test.value (rule 5)", b"test.value", 4, err("UnexpectedEof")),
        truncated("err_eof_in_value_type", "Truncated inside the value type of test.value (rule 5)", b"test.value", 12,
                  err("UnexpectedEof", key="test.value")),
        truncated("err_eof_in_value", "Truncated inside the UINT32 value of test.value (rule 5)", b"test.value", 16,
                  err("UnexpectedEof", key="test.value")),
        truncated("err_eof_in_string_value", "Truncated inside the string value of test.padding (rule 5)", b"pppp", 100,
                  err("UnexpectedEof", key="test.padding")),
        truncated("err_eof_in_tensor_name", "Truncated inside the name of the second tensor (rule 5)", t1_ok, 9,
                  err("UnexpectedEof")),
        truncated("err_eof_in_tensor_dims", "Truncated inside ne of tensor t1 (rule 5)", t1_ok, 18,
                  err("UnexpectedEof", tensor="t1")),
        truncated("err_eof_in_tensor_type", "Truncated inside the type of tensor t1 (rule 5)", t1_ok, 28,
                  err("UnexpectedEof", tensor="t1")),
        truncated("err_eof_in_tensor_offset", "Truncated inside the offset of tensor t1 (rule 5)", t1_ok, 34,
                  err("UnexpectedEof", tensor="t1")),
    ]
    # Arrays that run past the end are built without tensors, so nothing follows them.
    meta_only = kvs_bytes(BASE_KVS)
    cases += [
        ErrorCase("err_eof_in_array", "An ARRAY[UINT32] claiming 40 elements with 3 present before the end of the file "
                  "(rule 9: count × size against the bytes left)",
                  header(0, 4) + meta_only + raw_kv(b"test.array", ARRAY, struct.pack("<IQ", UINT32, 40) + bytes(12)),
                  err("UnexpectedEof", key="test.array")),
        ErrorCase("err_eof_in_string_array", "An ARRAY[STRING] claiming 100 elements, 3 present: 8 bytes per element "
                  "don't fit in the bytes left (rule 9)",
                  header(0, 4) + meta_only + raw_kv(b"test.strings", ARRAY, struct.pack("<IQ", STRING, 100)
                                                    + b"".join(g.encode_string(s) for s in ("a", "b", "c"))),
                  err("UnexpectedEof", key="test.strings")),
        ErrorCase("err_eof_in_string_element", "An ARRAY[STRING] whose last element claims 50 bytes with 5 present (rule 5)",
                  header(0, 4) + meta_only + raw_kv(b"test.strings", ARRAY, struct.pack("<IQ", STRING, 2)
                                                    + g.encode_string("a") + struct.pack("<Q", 50) + b"bcdef"),
                  err("UnexpectedEof", key="test.strings")),
    ]
    # Rule 6
    cases += [
        kv_case("err_empty_key", "A key of length 0 (rule 6)", raw_kv(b"", UINT32, struct.pack("<I", 1)), err("InvalidKey")),
        kv_case("err_key_with_nul", "A key containing a NUL byte (rule 6)", raw_kv(b"test.a\x00b", UINT32, struct.pack("<I", 1)),
                err("InvalidKey")),
        kv_case("err_key_not_utf8", "A key that is not valid UTF-8 (rule 6)", raw_kv(b"test.\xff\xfe", UINT32, struct.pack("<I", 1)),
                err("InvalidKey")),
        kv_case("err_key_too_long", f"A key length of {g.MAX_KEY_LEN + 1} (one above MAX_KEY_LEN) in a small file: "
                "rejected from the length prefix (rule 6)", struct.pack("<Q", g.MAX_KEY_LEN + 1) + b"test.x", err("InvalidKey")),
        kv_case("err_duplicate_key", "test.value appears twice (rule 6)", g.encode_kv("test.value", UINT32, 8),
                err("DuplicateKey", key="test.value")),
    ]
    # Rule 7
    cases += [
        kv_case("err_value_type_13", "Value type 13, one above FLOAT64 (rule 7)", raw_kv(b"test.bad", 13, struct.pack("<I", 1)),
                err("InvalidValueType", key="test.bad")),
        kv_case("err_array_element_type_13", "An array with element type 13 (rule 7)",
                raw_kv(b"test.bad", ARRAY, struct.pack("<IQ", 13, 1) + bytes(4)), err("InvalidValueType", key="test.bad")),
        kv_case("err_nested_array", "An array of arrays (rule 7)",
                raw_kv(b"test.nested", ARRAY, struct.pack("<IQ", ARRAY, 1) + struct.pack("<IQ", UINT8, 1) + b"\x01"),
                err("NestedArray", key="test.nested")),
    ]
    # Rule 8
    cases += [
        kv_case("err_string_too_long", f"A string value claiming {g.MAX_STRING_LEN + 1} bytes (one above MAX_STRING_LEN) "
                "in a file of a few hundred bytes: the reader must fail before allocating (rule 8)",
                raw_kv(b"test.huge", STRING, struct.pack("<Q", g.MAX_STRING_LEN + 1) + b"abc"), err("StringTooLong", key="test.huge")),
        kv_case("err_string_element_too_long", f"A string array element claiming {g.MAX_STRING_LEN + 1} bytes in a small "
                "file (rule 8)", raw_kv(b"test.huge", ARRAY, struct.pack("<IQ", STRING, 2) + g.encode_string("a")
                                        + struct.pack("<Q", g.MAX_STRING_LEN + 1) + b"abc"),
                err("StringTooLong", key="test.huge")),
    ]
    # Rule 9
    cases += [
        kv_case("err_array_too_long", f"An ARRAY[UINT8] claiming {g.MAX_ARRAY_LEN + 1} elements (one above MAX_ARRAY_LEN) "
                "in a file of a few hundred bytes: the reader must fail before allocating (rule 9)",
                raw_kv(b"test.huge", ARRAY, struct.pack("<IQ", UINT8, g.MAX_ARRAY_LEN + 1) + bytes(8)),
                err("ArrayTooLong", key="test.huge")),
        kv_case("err_string_array_too_long", f"An ARRAY[STRING] claiming {g.MAX_ARRAY_LEN + 1} elements in a small file (rule 9)",
                raw_kv(b"test.huge", ARRAY, struct.pack("<IQ", STRING, g.MAX_ARRAY_LEN + 1) + g.encode_string("a")),
                err("ArrayTooLong", key="test.huge")),
    ]
    # Rule 10
    cases += [
        kv_case("err_bool_2", "A BOOL value byte of 2 (rule 10)", raw_kv(b"test.flag", BOOL, b"\x02"), err("InvalidBool", key="test.flag")),
        kv_case("err_bool_array_2", "An ARRAY[BOOL] with an element byte of 2 (rule 10)",
                raw_kv(b"test.flags", ARRAY, struct.pack("<IQ", BOOL, 3) + b"\x01\x00\x02"), err("InvalidBool", key="test.flags")),
    ]
    # Rule 11
    cases += [
        kv_case("err_string_not_utf8", "A string value that is not UTF-8 (a lone continuation byte, rule 11)",
                raw_kv(b"test.text", STRING, g.encode_string(b"ab\x80cd")), err("InvalidUtf8", key="test.text")),
        kv_case("err_string_element_not_utf8", "A string array element with an overlong encoding (0xc0 0xaf, rule 11)",
                raw_kv(b"test.texts", ARRAY, struct.pack("<IQ", STRING, 2) + g.encode_string("ok") + g.encode_string(b"\xc0\xaf")),
                err("InvalidUtf8", key="test.texts")),
        kv_case("err_string_surrogate", "A string value with a UTF-8-encoded surrogate (0xed 0xa0 0x80, rule 11)",
                raw_kv(b"test.text", STRING, g.encode_string(b"\xed\xa0\x80")), err("InvalidUtf8", key="test.text")),
    ]
    # Rule 12
    cases += [
        kv_case("err_alignment_uint64", "general.alignment = 32 as UINT64 (rule 12)",
                g.encode_kv("general.alignment", UINT64, 32), err("InvalidAlignment", key="general.alignment")),
    ]
    for a, label in ((0, "0"), (3, "3"), (2**21, "2_21")):
        cases.append(kv_case(f"err_alignment_{label}", f"general.alignment = {a} (UINT32, rule 12)",
                             g.encode_kv("general.alignment", UINT32, a), err("InvalidAlignment", key="general.alignment")))
    # Rule 13
    cases.append(kv_case("err_split_count_2", "split.count = 2 (UINT16): a shard of a split file (rule 13)",
                         g.encode_kv("split.count", UINT16, 2), err("SplitFile", key="split.count")))
    # Rule 14
    cases += [
        info_case("err_tensor_name_64", "A tensor name of 64 bytes, one above the limit (rule 14)",
                  [t0_ok, ti("t" * 64, [32, 1], Q8_0_ID, 32)], err("InvalidTensorName")),
        info_case("err_tensor_name_nul", "A tensor name with a NUL byte (rule 14)",
                  [t0_ok, ti(b"t\x001", [32, 1], Q8_0_ID, 32)], err("InvalidTensorName")),
        info_case("err_tensor_name_not_utf8", "A tensor name that is not UTF-8 (rule 14)",
                  [t0_ok, ti(b"t\xff", [32, 1], Q8_0_ID, 32)], err("InvalidTensorName")),
        info_case("err_duplicate_tensor", "Two tensors named t0 (rule 14)",
                  [t0_ok, ti("t0", [32, 1], Q8_0_ID, 32)], err("DuplicateTensor", tensor="t0")),
    ]
    # Rule 15
    cases.append(info_case("err_n_dims_5", "n_dims = 5 (rule 15)", [t0_ok, ti("t1", [32, 1, 1, 1, 1], Q8_0_ID, 32)],
                           err("RankTooLarge", tensor="t1")))
    # Rule 16
    cases += [
        info_case("err_dim_2_63", "A dim of 2^63 (rule 16)", [t0_ok, ti("t1", [32, 2**63], Q8_0_ID, 32)],
                  err("SizeOverflow", tensor="t1")),
        info_case("err_numel_overflow", "Dims 2^32 and 2^32: each fits, their product exceeds 2^63 - 1 (rule 16)",
                  [t0_ok, ti("t1", [2**32, 2**32], F32_ID, 32)], err("SizeOverflow", tensor="t1")),
    ]
    # Rule 17
    for tid in (4, 31, 44, 2**32 - 1):
        cases.append(info_case(f"err_type_{tid}", f"ggml type id {tid} ({'removed' if tid in (4, 31) else 'unknown'}, rule 17)",
                               [t0_ok, ti("t1", [32, 1], tid, 32)], err("UnknownGgmlType", tensor="t1")))
    # Rule 18
    cases.append(info_case("err_partial_block", "A Q4_K tensor with a row length of 128, not a multiple of its block size 256 (rule 18)",
                           [t0_ok, ti("t1", [128, 1], Q4_K_ID, 32)], err("PartialBlock", tensor="t1")))
    # Rule 19
    cases.append(info_case("err_nbytes_overflow", "An I64 tensor of 2^62 elements: numel fits, numel · 8 bytes overflows (rule 19)",
                           [t0_ok, ti("t1", [2**62], I64_ID, 32)], err("SizeOverflow", tensor="t1")))
    # Rules 20 and 21 (the data is all in the file, so rule 22 holds)
    cases += [
        info_case("err_misaligned_offset", "Tensor t1 at offset 48, not a multiple of the alignment 32 (rule 20)",
                  [t0_ok, ti("t1", [32, 1], Q8_0_ID, 48)], err("MisalignedTensor", tensor="t1"), trailing=64),
        info_case("err_offset_gap", "Tensor t1 at offset 64 instead of 32: a gap of a whole alignment unit (rule 21)",
                  [t0_ok, ti("t1", [32, 1], Q8_0_ID, 64)], err("NonContiguous", tensor="t1"), trailing=64),
        info_case("err_offset_overlap", "Tensor t1 at offset 0, overlapping t0 (rule 21)",
                  [t0_ok, ti("t1", [32, 1], Q8_0_ID, 0)], err("NonContiguous", tensor="t1")),
        info_case("err_offsets_swapped", "t0 at offset 32 and t1 at offset 0: the data is in the file in the other order "
                  "(rule 21)", [ti("t0", [4, 2], F32_ID, 32), ti("t1", [32, 1], Q8_0_ID, 0)], err("NonContiguous", tensor="t0")),
    ]
    # Rule 22
    exact = g.build_gguf(BASE_KVS, base_tensors("err_data_past_end"), pad_last=False)
    cases += [
        ErrorCase("err_data_past_end", "The last tensor's data ends one byte past the end of the file (rule 22)",
                  exact[:-1], err("DataOutOfBounds", tensor="t1")),
        ErrorCase("err_no_data_section", "Two tensor infos and nothing after them: the data section is missing (rule 22)",
                  _no_data_section(), err("DataOutOfBounds", tensor="t0")),
    ]
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate malformed case names: {sorted(n for n in names if names.count(n) > 1)}")
    return cases


def _no_data_section() -> bytes:
    ts = base_tensors("err_no_data_section")
    head = header(len(ts), len(BASE_KVS)) + kvs_bytes(BASE_KVS)
    head += b"".join(g.encode_tensor_info(t.name, t.ne, t.type_id, off) for t, off in zip(ts, (0, 32)))
    return head


# ---------------------------------------------------------------------------------------------
# Real files: llama.cpp's vocabulary files at the reference commit (manifest entries).

REAL_FILES = ("ggml-vocab-llama-bpe", "ggml-vocab-llama-spm", "ggml-vocab-aquila", "ggml-vocab-gemma-4")


def real_case_name(entry: str) -> str:
    return g.REAL_PREFIX + entry.replace("-", "_")


# ---------------------------------------------------------------------------------------------
# gguf-py: writing and reading back.


def write_with_gguf_py(case: ValidCase, path: str) -> bytes:
    """Writes `case` with GGUFWriter (general.architecture comes from the writer itself)."""
    if case.kvs[0] != ARCH:
        raise SystemExit(f"{case.name}: the first key must be {ARCH}")
    w = GGUFWriter(path, ARCH[2])
    for key, vtype, value in case.kvs[1:]:
        if key == "general.alignment":
            w.add_custom_alignment(value)
        elif vtype == ARRAY:
            w.add_key_value(key, [plain(value.element_type, v) for v in value.values], ARRAY, sub_type=gguf.GGUFValueType(value.element_type))
        else:
            w.add_key_value(key, plain(vtype, value), gguf.GGUFValueType(vtype))
    for t in case.tensors:
        name, b, s, _ = g.GGML_TYPES[t.type_id]
        qtype = gguf.GGMLQuantizationType(t.type_id)
        shape = tuple(reversed(t.ne))
        if b == 1 and name in ("F32", "F16", "I8", "I16", "I32", "I64", "F64"):
            np_dtype = {"F32": "<f4", "F16": "<f2", "I8": "i1", "I16": "<i2", "I32": "<i4", "I64": "<i8", "F64": "<f8"}[name]
            w.add_tensor(t.name, np.frombuffer(t.data, dtype=np_dtype).reshape(shape))
        else:
            rows = shape[:-1] if shape else ()
            byte_shape = rows + ((shape[-1] // b * s) if shape else s,)
            w.add_tensor(t.name, np.frombuffer(t.data, dtype=np.uint8).reshape(byte_shape), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(path, "rb") as fh:
        return fh.read()


def plain(vtype: int, value: Any) -> Any:
    """A value as gguf-py's writer takes it (floats as Python floats from their exact bits)."""
    if isinstance(value, Float):
        return struct.unpack("<f" if value.width == 32 else "<d", struct.pack("<I" if value.width == 32 else "<Q", value.bits))[0]
    return value


def reader_value(field: Any) -> tuple[int, Any]:
    """(value type, value) of a GGUFReader field, in `ggmllib.read_gguf`'s representation."""
    vtype = int(field.types[0])

    def scalar(t: int, part: Any) -> Any:
        if t == STRING:
            return bytes(part).decode("utf-8")
        if t == FLOAT32:
            return Float(int(part.view(np.uint32)[0]), 32)
        if t == FLOAT64:
            return Float(int(part.view(np.uint64)[0]), 64)
        if t == BOOL:
            return bool(part[0])
        return int(part[0])

    if vtype == ARRAY:
        etype = int(field.parts[3][0])
        return vtype, Array(etype, tuple(scalar(etype, field.parts[i]) for i in field.data))
    return vtype, scalar(vtype, field.parts[-1])


def reader_view(path: str) -> g.GgufFile:
    """A GGUFReader read of `path` as a `ggmllib.GgufFile` (data_offset as formats.md §2.1 defines it)."""
    r = GGUFReader(path)
    f = g.GgufFile(version=int(r.fields["GGUF.version"].parts[0][0]), alignment=int(r.alignment), header_end=0, data_offset=0)
    end = g.HEADER_BYTES
    for key, field in r.fields.items():
        if key.startswith("GGUF."):
            continue
        vtype, value = reader_value(field)
        f.metadata.append((key, vtype, value))
        end = field.offset + sum(int(p.nbytes) for p in field.parts)
    for t in r.tensors:
        f.tensors.append(g.TensorInfo(t.name, int(t.tensor_type), [int(d) for d in t.shape], int(t.data_offset) - int(r.data_offset),
                                      int(t.n_bytes)))
        end = t.field.offset + sum(int(p.nbytes) for p in t.field.parts)
    f.header_end = end
    f.data_offset = int(r.data_offset) if r.tensors else end
    if int(r.data_offset) != g.round_up(end, f.alignment):
        raise SystemExit(f"{path}: GGUFReader's data offset {r.data_offset} is not header_end {end} rounded up")
    return f


# ---------------------------------------------------------------------------------------------
# Writing the cases.


def versions_now() -> dict[str, str]:
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "numpy": np.__version__,
        "gguf": importlib.metadata.version("gguf"),
    }


def version_problems() -> list[str]:
    have = versions_now()
    pins = g.pinned_versions(REQUIREMENTS)
    problems = [] if have["python"] == PYTHON else [f"Python {have['python']} is running, the fixtures are generated with Python {PYTHON}"]
    return problems + [f"{p} {have[p]} is installed, requirements.txt pins {pins.get(p)}" for p in PACKAGES if pins.get(p) != have[p]]


def expectation(name: str, description: str, expect: Any, body: dict[str, Any] | None, versions: dict[str, str]) -> dict[str, Any]:
    e: dict[str, Any] = {"schema_version": g.GGUF_SCHEMA_VERSION, "case": name, "description": description, "expect": expect}
    if body is not None:
        e.update(body)
    e["generator"] = GENERATOR
    e["versions"] = versions
    return e


def check_against_definition(case: ValidCase, parsed: g.GgufFile, data: bytes) -> None:
    """The file says what the case defines: metadata, tensor names, types, ne and data bytes."""
    if parsed.metadata != list(case.kvs):
        for got, want in zip(parsed.metadata, case.kvs):
            if got != want:
                raise SystemExit(f"{case.name}: metadata {got[0]!r} reads back as {got[1:]}, defined as {want[1:]}")
        raise SystemExit(f"{case.name}: {len(parsed.metadata)} key-value pairs, {len(case.kvs)} defined")
    if parsed.version != case.version or parsed.alignment != case.alignment:
        raise SystemExit(f"{case.name}: version/alignment {parsed.version}/{parsed.alignment}")
    if [(t.name, t.type_id, t.ne) for t in parsed.tensors] != [(t.name, t.type_id, t.ne) for t in case.tensors]:
        raise SystemExit(f"{case.name}: tensor infos differ from the definition")
    for info, t in zip(parsed.tensors, case.tensors):
        start = parsed.data_offset + info.offset
        if data[start:start + info.nbytes] != t.data:
            raise SystemExit(f"{case.name}: data of {t.name} differs")


def write_pair(out_dir: str, name: str, exp: dict[str, Any], data: bytes | None) -> None:
    if data is not None:
        with open(os.path.join(out_dir, name + ".gguf"), "wb") as fh:
            fh.write(data)
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(fixturelib.canonical_json(exp))


def generate(out_dir: str, cache: str) -> int:
    versions = versions_now()
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in valid_cases():
            mine = case.build()
            if case.writer == "gguf":
                data = write_with_gguf_py(case, os.path.join(tmp, case.name + ".gguf"))
                if data != mine:
                    raise SystemExit(f"{case.name}: the byte-level writer and GGUFWriter write different bytes")
            else:
                data = mine
            parsed = g.read_gguf(data)
            check_against_definition(case, parsed, data)
            body = g.expectation_body(parsed, data)
            if case.gguf_reader:
                path = os.path.join(tmp, case.name + ".check.gguf")
                with open(path, "wb") as fh:
                    fh.write(data)
                if g.expectation_body(reader_view(path), data) != body:
                    raise SystemExit(f"{case.name}: gguf-py's GGUFReader and ggmllib.read_gguf disagree")
            description = case.description
            if case.writer == "bytes":
                description += f". Written by the generator's byte-level writer ({case.why_bytes})"
            write_pair(out_dir, case.name, expectation(case.name, description, "ok", body, versions), data)
            n += 1
    for ec in error_cases():
        try:
            g.read_gguf(ec.data)
        except g.GgufError as e:
            if e.expect() != ec.expect:
                raise SystemExit(f"{ec.name}: expected {ec.expect}, the reference reader says {e.expect()} ({e})")
        else:
            raise SystemExit(f"{ec.name}: the reference reader accepts it")
        write_pair(out_dir, ec.name, expectation(ec.name, ec.description, ec.expect, None, versions), ec.data)
        n += 1
    for entry in REAL_FILES:
        path = os.path.join(cache, "gguf", entry + ".gguf")
        if not os.path.isfile(path):
            raise SystemExit(f"{path} is missing: run python tools/reference/fetch_fixtures.py {entry}")
        with open(path, "rb") as fh:
            data = fh.read()
        body = g.expectation_body(reader_view(path), data, ends_only=True)
        if g.expectation_body(g.read_gguf(data), data, ends_only=True) != body:
            raise SystemExit(f"{entry}: gguf-py's GGUFReader and ggmllib.read_gguf disagree")
        name = real_case_name(entry)
        desc = (f"llama.cpp's models/{entry}.gguf at commit 75bfc7d (manifest entry {entry}, fetched with fetch_fixtures.py; "
                f"no copy here). Read with gguf-py's GGUFReader; arrays list their length and only their first and last element")
        write_pair(out_dir, name, expectation(name, desc, "ok", body, versions), None)
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/gguf)")
    parser.add_argument("--cache", default=DEFAULT_CACHE, help="fixture cache with the real files (default: fixtures/cache)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="generate with versions other than the pinned ones (never for committed files)")
    args = parser.parse_args(argv)
    if IMPORT_ERROR is not None:
        print(f"error: {IMPORT_ERROR}. Install tools/reference/requirements.txt (docs/dev-environment.md).", file=sys.stderr)
        return 2
    mismatch = version_problems()
    if mismatch and not args.allow_version_mismatch:
        for line in mismatch:
            print(f"error: {line}", file=sys.stderr)
        return 2
    if not args.check:
        if os.path.isdir(args.out):
            shutil.rmtree(args.out)
        n = generate(args.out, args.cache)
        print(f"wrote {n} cases to {args.out}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        n = generate(tmp, args.cache)
        problems = fixturelib.compare_trees(args.out, tmp)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s); run python {GENERATOR} and commit the result", file=sys.stderr)
        return 1
    print(f"ok: {n} cases match {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
