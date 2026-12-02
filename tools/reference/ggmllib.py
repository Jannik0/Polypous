"""GGUF and ggml block helpers for the quantization and GGUF fixtures (docs/testing-strategy.md §3.12).

Standard library only (Python 3.12+), so CI, `tools/ci/check_fixtures.py` and the unit tests can use
it without NumPy or gguf-py. It holds:

- the ggml type table of docs/specs/formats.md §2.2 and the GGUF value types of §2.3;
- a byte-level GGUF writer (`encode_*`, `build_gguf`) that follows formats.md §2.1, for the files
  gguf-py's `GGUFWriter` can't write (version 2, no padding after a tensor-less header, trailing
  bytes, empty arrays, every malformed file); `gen_gguf.py` checks that it writes the same bytes as
  `GGUFWriter` wherever both can write a file;
- `read_gguf`, a GGUF reader written from formats.md §2.1–§2.4: it applies the 22 validation rules in
  file order and raises `GgufError` with the rule's error kind and context for the first violation.
  It defines what the expectation files say, and the unit tests run it over every committed GGUF
  test file (standard library only, in CI);
- the checks of the quant sidecar (schema version 1) and of the GGUF expectation (schema version 1),
  used by `tools/ci/check_fixtures.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------------------------
# ggml types (formats.md §2.2): id -> (name, block size B, bytes per block S, tier).
# Tiers as quantization.md §1: native, fallback, float, unsupported, non-float.

GGML_TYPES: dict[int, tuple[str, int, int, str]] = {
    0: ("F32", 1, 4, "float"),
    1: ("F16", 1, 2, "float"),
    2: ("Q4_0", 32, 18, "fallback"),
    3: ("Q4_1", 32, 20, "fallback"),
    6: ("Q5_0", 32, 22, "fallback"),
    7: ("Q5_1", 32, 24, "fallback"),
    8: ("Q8_0", 32, 34, "native"),
    9: ("Q8_1", 32, 36, "unsupported"),
    10: ("Q2_K", 256, 84, "fallback"),
    11: ("Q3_K", 256, 110, "fallback"),
    12: ("Q4_K", 256, 144, "native"),
    13: ("Q5_K", 256, 176, "native"),
    14: ("Q6_K", 256, 210, "native"),
    15: ("Q8_K", 256, 292, "unsupported"),
    16: ("IQ2_XXS", 256, 66, "fallback"),
    17: ("IQ2_XS", 256, 74, "fallback"),
    18: ("IQ3_XXS", 256, 98, "fallback"),
    19: ("IQ1_S", 256, 50, "fallback"),
    20: ("IQ4_NL", 32, 18, "fallback"),
    21: ("IQ3_S", 256, 110, "fallback"),
    22: ("IQ2_S", 256, 82, "fallback"),
    23: ("IQ4_XS", 256, 136, "fallback"),
    24: ("I8", 1, 1, "non-float"),
    25: ("I16", 1, 2, "non-float"),
    26: ("I32", 1, 4, "non-float"),
    27: ("I64", 1, 8, "non-float"),
    28: ("F64", 1, 8, "unsupported"),
    29: ("IQ1_M", 256, 56, "fallback"),
    30: ("BF16", 1, 2, "float"),
    34: ("TQ1_0", 256, 54, "fallback"),
    35: ("TQ2_0", 256, 66, "fallback"),
    39: ("MXFP4", 32, 17, "fallback"),
    40: ("NVFP4", 64, 36, "fallback"),
    41: ("Q1_0", 128, 18, "unsupported"),
    42: ("Q2_0", 64, 18, "unsupported"),
    43: ("F8_E4M3", 1, 1, "unsupported"),
}
GGML_IDS: dict[str, int] = {name: tid for tid, (name, _, _, _) in GGML_TYPES.items()}
NATIVE_TYPES = tuple(name for name, _, _, tier in GGML_TYPES.values() if tier == "native")
FALLBACK_TYPES = tuple(name for name, _, _, tier in GGML_TYPES.values() if tier == "fallback")


def block_geometry(type_name: str) -> tuple[int, int]:
    """(block size B, bytes per block S) of a ggml type by name (formats.md §2.2)."""
    _, b, s, _ = GGML_TYPES[GGML_IDS[type_name]]
    return b, s


def row_bytes(type_name: str, row_len: int) -> int:
    """Bytes of one row of `row_len` elements; `row_len` must be a multiple of the block size."""
    b, s = block_geometry(type_name)
    if row_len % b:
        raise ValueError(f"row length {row_len} is not a multiple of {type_name}'s block size {b}")
    return row_len // b * s


# ---------------------------------------------------------------------------------------------
# GGUF value types (formats.md §2.3).

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
VALUE_TYPE_NAMES = (
    "UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "BOOL", "STRING", "ARRAY",
    "UINT64", "INT64", "FLOAT64",
)
VALUE_TYPE_IDS = {name: i for i, name in enumerate(VALUE_TYPE_NAMES)}
# Fixed-size types: struct code (little-endian, unsigned for the floats: their bit patterns).
SCALAR_CODES = {
    UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I", INT32: "i", FLOAT32: "I",
    BOOL: "B", UINT64: "Q", INT64: "q", FLOAT64: "Q",
}
INTEGER_TYPES = (UINT8, INT8, UINT16, INT16, UINT32, INT32, UINT64, INT64)

# Reader limits (formats.md §2.4).
MAX_TENSORS = 1_048_576
MAX_METADATA = 65_536
MAX_KEY_LEN = 65_535
MAX_STRING_LEN = 67_108_864
MAX_ARRAY_LEN = 16_777_216
MAX_TENSOR_NAME = 63
MAX_DIMS = 4
MAX_ALIGNMENT = 1_048_576
DEFAULT_ALIGNMENT = 32
I64_MAX = 2**63 - 1
USIZE_MAX = 2**64 - 1  # the reader runs on 64-bit hosts; rule 16's 32-bit check is the Rust reader's
MIN_KV_BYTES = 14  # an empty-ish key-value pair: key length (8), 1 key byte, value type (4), 1 byte
MIN_TENSOR_INFO_BYTES = 24  # name length (8), n_dims (4), type (4), offset (8)
HEADER_BYTES = 24
MAGIC = b"GGUF"

# The error kinds of formats.md §2.4 (one per rule, some rules have two).
ERROR_KINDS = (
    "FileTooSmall", "InvalidMagic", "BigEndian", "UnsupportedVersion", "TooManyTensors",
    "TooManyMetadata", "UnexpectedEof", "InvalidKey", "DuplicateKey", "InvalidValueType",
    "NestedArray", "StringTooLong", "ArrayTooLong", "InvalidBool", "InvalidUtf8", "InvalidAlignment",
    "SplitFile", "InvalidTensorName", "DuplicateTensor", "RankTooLarge", "SizeOverflow",
    "UnknownGgmlType", "PartialBlock", "MisalignedTensor", "NonContiguous", "DataOutOfBounds",
)


@dataclass(frozen=True)
class Float:
    """A FLOAT32 or FLOAT64 metadata value, kept as its bit pattern so NaN payloads and -0 stay exact."""

    bits: int
    width: int  # 32 or 64

    @staticmethod
    def f32(value: float) -> "Float":
        return Float(struct.unpack("<I", struct.pack("<f", value))[0], 32)

    @staticmethod
    def f64(value: float) -> "Float":
        return Float(struct.unpack("<Q", struct.pack("<d", value))[0], 64)

    def hex(self) -> str:
        return f"0x{self.bits:0{self.width // 4}x}"


@dataclass(frozen=True)
class Array:
    """An ARRAY metadata value: its element type and its elements (decoded as `read_gguf` does)."""

    element_type: int
    values: tuple[Any, ...]


# ---------------------------------------------------------------------------------------------
# Byte-level writer (formats.md §2.1).


def encode_string(s: str | bytes) -> bytes:
    """A GGUF string: u64 byte length, then the bytes (no terminator)."""
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def encode_scalar(vtype: int, value: Any) -> bytes:
    """The bytes of a fixed-size value. Floats are `Float` bit patterns or Python floats."""
    if vtype in (FLOAT32, FLOAT64):
        if isinstance(value, Float):
            bits = value.bits
        else:
            bits = (Float.f32 if vtype == FLOAT32 else Float.f64)(value).bits
        return struct.pack("<" + SCALAR_CODES[vtype], bits)
    if vtype == BOOL:
        return struct.pack("<B", int(value))
    return struct.pack("<" + SCALAR_CODES[vtype], value)


def encode_value(vtype: int, value: Any) -> bytes:
    """The bytes of a value of type `vtype` (without the type id). Arrays are `Array` values."""
    if vtype == STRING:
        return encode_string(value)
    if vtype == ARRAY:
        if not isinstance(value, Array):
            raise TypeError("an ARRAY value must be an Array")
        out = struct.pack("<IQ", value.element_type, len(value.values))
        return out + b"".join(encode_value(value.element_type, v) for v in value.values)
    return encode_scalar(vtype, value)


def encode_kv(key: str | bytes, vtype: int, value: Any) -> bytes:
    """A key-value pair: the key (a string), the value type (u32) and the value."""
    return encode_string(key) + struct.pack("<I", vtype) + encode_value(vtype, value)


def encode_tensor_info(name: str | bytes, ne: list[int], type_id: int, offset: int) -> bytes:
    """A tensor info: name, n_dims (u32), ne (innermost first, u64 each), type (u32), offset (u64)."""
    return (
        encode_string(name)
        + struct.pack("<I", len(ne))
        + b"".join(struct.pack("<Q", d) for d in ne)
        + struct.pack("<IQ", type_id, offset)
    )


def round_up(x: int, n: int) -> int:
    return (x + n - 1) // n * n


def tensor_nbytes(type_id: int, ne: list[int]) -> int:
    """`(numel / B) · S` of formats.md §2.1 (rule 18 makes it exact)."""
    _, b, s, _ = GGML_TYPES[type_id]
    return math.prod(ne) // b * s


@dataclass
class TensorSpec:
    """A tensor of a valid GGUF test file: its info and its data bytes."""

    name: str
    type_id: int
    ne: list[int]
    data: bytes


def build_gguf(
    kvs: list[tuple[str, int, Any]],
    tensors: list[TensorSpec],
    *,
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
    pad_header: bool = True,
    pad_last: bool = True,
    trailing: bytes = b"",
) -> bytes:
    """A GGUF file laid out as formats.md §2.1 (and as gguf-py's GGUFWriter writes it).

    Offsets are packed in file order (rule 21). `pad_header` pads the end of the tensor infos to the
    alignment even without tensors (GGUFWriter does; llama.cpp's vocabulary files don't). `pad_last`
    pads the last tensor's data to the alignment (GGUFWriter does). `trailing` is appended. The
    caller passes the alignment that matches `general.alignment` in `kvs` (or the default 32).
    """
    out = bytearray(MAGIC + struct.pack("<IQQ", version, len(tensors), len(kvs)))
    for key, vtype, value in kvs:
        out += encode_kv(key, vtype, value)
    offset = 0
    for t in tensors:
        if len(t.data) != tensor_nbytes(t.type_id, t.ne):
            raise ValueError(f"tensor {t.name}: {len(t.data)} data bytes, its type and ne need {tensor_nbytes(t.type_id, t.ne)}")
        out += encode_tensor_info(t.name, t.ne, t.type_id, offset)
        offset = round_up(offset + len(t.data), alignment)
    if tensors or pad_header:
        out += bytes(round_up(len(out), alignment) - len(out))
    for i, t in enumerate(tensors):
        out += t.data
        if pad_last or i + 1 < len(tensors):
            out += bytes(round_up(len(t.data), alignment) - len(t.data))
    return bytes(out + trailing)


# ---------------------------------------------------------------------------------------------
# Reader (formats.md §2.1–§2.4).


class GgufError(Exception):
    """A rule of formats.md §2.4 is violated. `kind` is its ErrorKind; `key`/`tensor` the context."""

    def __init__(self, kind: str, message: str, key: str | None = None, tensor: str | None = None):
        assert kind in ERROR_KINDS, kind
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.key = key
        self.tensor = tensor

    def expect(self) -> dict[str, Any]:
        """The `expect` value of an expectation file for this error."""
        e: dict[str, Any] = {"error": self.kind}
        if self.key is not None:
            e["key"] = self.key
        if self.tensor is not None:
            e["tensor"] = self.tensor
        return e


@dataclass
class TensorInfo:
    name: str
    type_id: int
    ne: list[int]
    offset: int
    nbytes: int


@dataclass
class GgufFile:
    version: int
    alignment: int
    header_end: int
    data_offset: int
    metadata: list[tuple[str, int, Any]] = field(default_factory=list)
    tensors: list[TensorInfo] = field(default_factory=list)


def _utf8(b: bytes) -> str | None:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return None


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def left(self) -> int:
        return len(self.data) - self.pos

    def take(self, n: int, what: str, key: str | None = None, tensor: str | None = None) -> bytes:
        if n > self.left():
            raise GgufError("UnexpectedEof", f"{what}: needs {n} bytes at offset {self.pos}, {self.left()} left", key, tensor)
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self, what: str, key: str | None = None, tensor: str | None = None) -> int:
        return struct.unpack("<I", self.take(4, what, key, tensor))[0]

    def u64(self, what: str, key: str | None = None, tensor: str | None = None) -> int:
        return struct.unpack("<Q", self.take(8, what, key, tensor))[0]


def _read_string_value(c: _Cursor, key: str, what: str) -> str:
    n = c.u64(f"{what} length", key)
    if n > MAX_STRING_LEN:
        raise GgufError("StringTooLong", f"{what} of {n} bytes, the limit is {MAX_STRING_LEN}", key)
    s = _utf8(c.take(n, what, key))
    if s is None:
        raise GgufError("InvalidUtf8", f"{what} is not valid UTF-8", key)
    return s


def _read_scalar(c: _Cursor, vtype: int, key: str, what: str) -> Any:
    code = SCALAR_CODES[vtype]
    (v,) = struct.unpack("<" + code, c.take(struct.calcsize(code), what, key))
    if vtype == BOOL:
        if v > 1:
            raise GgufError("InvalidBool", f"{what} is {v}, a BOOL must be 0 or 1", key)
        return bool(v)
    if vtype == FLOAT32:
        return Float(v, 32)
    if vtype == FLOAT64:
        return Float(v, 64)
    return v


def _read_value(c: _Cursor, vtype: int, key: str) -> Any:
    if vtype == STRING:
        return _read_string_value(c, key, "string value")
    if vtype != ARRAY:
        return _read_scalar(c, vtype, key, "value")
    etype = c.u32("array element type", key)
    if etype == ARRAY:
        raise GgufError("NestedArray", "an array of arrays", key)
    if etype >= len(VALUE_TYPE_NAMES):
        raise GgufError("InvalidValueType", f"array element type {etype}", key)
    count = c.u64("array length", key)
    if count > MAX_ARRAY_LEN:
        raise GgufError("ArrayTooLong", f"{count} elements, the limit is {MAX_ARRAY_LEN}", key)
    size = 8 if etype == STRING else struct.calcsize(SCALAR_CODES[etype])
    if count * size > c.left():
        raise GgufError("UnexpectedEof", f"array of {count} elements needs at least {count * size} bytes, {c.left()} left", key)
    if etype == STRING:
        values = tuple(_read_string_value(c, key, f"array element {i}") for i in range(count))
    else:
        values = tuple(_read_scalar(c, etype, key, f"array element {i}") for i in range(count))
    return Array(etype, values)


def read_gguf(data: bytes) -> GgufFile:
    """Parses and validates a GGUF file as formats.md §2.4 says, in file order. Raises GgufError."""
    if len(data) < HEADER_BYTES:
        raise GgufError("FileTooSmall", f"{len(data)} bytes, a GGUF file has at least {HEADER_BYTES}")
    c = _Cursor(data)
    if c.take(4, "magic") != MAGIC:
        raise GgufError("InvalidMagic", "the file does not start with GGUF")
    version = c.u32("version")
    # Rule 3, in llama.cpp's order: 0 is a bad version, then a version with its low 16 bits zero is a
    # byte-swapped (big-endian) file, then everything but 2 and 3.
    if version != 0 and version & 0xFFFF == 0:
        raise GgufError("BigEndian", f"version {version:#010x} looks byte-swapped")
    if version not in (2, 3):
        raise GgufError("UnsupportedVersion", f"version {version}")
    tensor_count = c.u64("tensor count")
    kv_count = c.u64("metadata count")
    if tensor_count > MAX_TENSORS:
        raise GgufError("TooManyTensors", f"{tensor_count} tensors, the limit is {MAX_TENSORS}")
    if kv_count > MAX_METADATA:
        raise GgufError("TooManyMetadata", f"{kv_count} key-value pairs, the limit is {MAX_METADATA}")
    # Rule 4's remaining-bytes check, per count, the tensor count first (after both limits).
    if tensor_count * MIN_TENSOR_INFO_BYTES > c.left():
        raise GgufError("UnexpectedEof", f"{tensor_count} tensor infos don't fit in {c.left()} bytes")
    if kv_count * MIN_KV_BYTES > c.left():
        raise GgufError("UnexpectedEof", f"{kv_count} key-value pairs don't fit in {c.left()} bytes")

    f = GgufFile(version=version, alignment=DEFAULT_ALIGNMENT, header_end=0, data_offset=0)
    keys: set[str] = set()
    for i in range(kv_count):
        n = c.u64(f"key length of pair {i}")
        if n == 0 or n > MAX_KEY_LEN:
            raise GgufError("InvalidKey", f"key of pair {i} has {n} bytes (1 to {MAX_KEY_LEN})")
        raw = c.take(n, f"key of pair {i}")
        key = _utf8(raw)
        if key is None or "\x00" in key:
            raise GgufError("InvalidKey", f"key of pair {i} is not UTF-8 or contains NUL")
        if key in keys:
            raise GgufError("DuplicateKey", f"key {key!r} appears twice", key)
        keys.add(key)
        vtype = c.u32("value type", key)
        if vtype >= len(VALUE_TYPE_NAMES):
            raise GgufError("InvalidValueType", f"value type {vtype}", key)
        value = _read_value(c, vtype, key)
        if key == "general.alignment":
            if vtype != UINT32 or not (1 <= value <= MAX_ALIGNMENT) or value & (value - 1):
                raise GgufError("InvalidAlignment", f"general.alignment must be a UINT32 power of two from 1 to {MAX_ALIGNMENT}", key)
            f.alignment = value
        if key == "split.count" and (vtype not in INTEGER_TYPES or value > 1):
            raise GgufError("SplitFile", f"split.count is {value!r}", key)
        f.metadata.append((key, vtype, value))

    names: set[str] = set()
    expected_offset = 0
    for i in range(tensor_count):
        n = c.u64(f"name length of tensor {i}")
        if n > MAX_TENSOR_NAME:
            raise GgufError("InvalidTensorName", f"name of tensor {i} has {n} bytes, the limit is {MAX_TENSOR_NAME}")
        name = _utf8(c.take(n, f"name of tensor {i}"))
        if name is None or "\x00" in name:
            raise GgufError("InvalidTensorName", f"name of tensor {i} is not UTF-8 or contains NUL")
        if name in names:
            raise GgufError("DuplicateTensor", f"tensor {name!r} appears twice", tensor=name)
        names.add(name)
        n_dims = c.u32("n_dims", tensor=name)
        if n_dims > MAX_DIMS:
            raise GgufError("RankTooLarge", f"{n_dims} dims, the limit is {MAX_DIMS}", tensor=name)
        ne = []
        numel = 1
        for d in range(n_dims):
            dim = c.u64(f"ne[{d}]", tensor=name)
            numel *= dim
            if dim > I64_MAX or numel > I64_MAX:
                raise GgufError("SizeOverflow", f"ne[{d}] = {dim} (or the element count) exceeds 2^63 - 1", tensor=name)
            ne.append(dim)
        type_id = c.u32("type", tensor=name)
        if type_id not in GGML_TYPES:
            raise GgufError("UnknownGgmlType", f"type id {type_id}", tensor=name)
        tname, b, s, _ = GGML_TYPES[type_id]
        row = ne[0] if ne else 1
        if row % b:
            raise GgufError("PartialBlock", f"row length {row} is not a multiple of {tname}'s block size {b}", tensor=name)
        offset = c.u64("offset", tensor=name)
        nbytes = numel // b * s
        if nbytes > USIZE_MAX or offset + nbytes > USIZE_MAX or round_up(offset + nbytes, f.alignment) > USIZE_MAX:
            raise GgufError("SizeOverflow", f"{nbytes} data bytes at offset {offset} overflow", tensor=name)
        if offset % f.alignment:
            raise GgufError("MisalignedTensor", f"offset {offset} is not a multiple of {f.alignment}", tensor=name)
        if offset != expected_offset:
            raise GgufError("NonContiguous", f"offset {offset}, expected {expected_offset}", tensor=name)
        expected_offset = round_up(offset + nbytes, f.alignment)
        f.tensors.append(TensorInfo(name, type_id, ne, offset, nbytes))

    f.header_end = c.pos
    f.data_offset = round_up(c.pos, f.alignment) if f.tensors else c.pos
    for t in f.tensors:
        end = f.data_offset + t.offset + t.nbytes
        if f.data_offset > USIZE_MAX or end > USIZE_MAX:
            raise GgufError("SizeOverflow", "the data range overflows", tensor=t.name)
        if end > len(data):
            raise GgufError("DataOutOfBounds", f"data ends at {end}, the file has {len(data)} bytes", tensor=t.name)
    return f


# ---------------------------------------------------------------------------------------------
# Expectations (testing-strategy.md §3.12, GGUF expectation schema version 1).

GGUF_SCHEMA_VERSION = 1
GGUF_OK_KEYS = (
    "schema_version", "case", "description", "expect", "version", "alignment", "data_offset",
    "metadata", "tensors", "generator", "versions",
)
GGUF_ERROR_KEYS = ("schema_version", "case", "description", "expect", "generator", "versions")
GGUF_VERSIONS_KEYS = ("python", "numpy", "gguf")
TENSOR_KEYS = ("name", "ggml_type", "ne", "shape", "offset", "byte_range", "sha256")
REAL_PREFIX = "real_"


def json_scalar(vtype: int, value: Any) -> Any:
    """A metadata value in an expectation: UINT64/INT64 as decimal strings, floats as hex bits."""
    if vtype in (UINT64, INT64):
        return str(value)
    if vtype in (FLOAT32, FLOAT64):
        return value.hex()
    return value


def json_value(vtype: int, value: Any, ends_only: bool = False) -> Any:
    """`json_scalar`, and arrays as `{"element_type", "len", "values"}`. With `ends_only` (the real
    files), `values` holds only the first and the last element (one for a 1-element array)."""
    if vtype != ARRAY:
        return json_scalar(vtype, value)
    vals = value.values
    if ends_only:
        vals = vals[:1] + vals[1:][-1:]
    return {
        "element_type": VALUE_TYPE_NAMES[value.element_type],
        "len": len(value.values),
        "values": [json_scalar(value.element_type, v) for v in vals],
    }


def expectation_body(f: GgufFile, data: bytes, ends_only: bool = False) -> dict[str, Any]:
    """The `version` … `tensors` keys of an ok expectation, from a parsed file and its bytes."""
    tensors = []
    for t in f.tensors:
        start = f.data_offset + t.offset
        tensors.append({
            "name": t.name,
            "ggml_type": GGML_TYPES[t.type_id][0],
            "ne": list(t.ne),
            "shape": list(reversed(t.ne)),
            "offset": t.offset,
            "byte_range": [start, start + t.nbytes],
            "sha256": hashlib.sha256(data[start:start + t.nbytes]).hexdigest(),
        })
    return {
        "version": f.version,
        "alignment": f.alignment,
        "data_offset": f.data_offset,
        "metadata": [
            {"key": k, "type": VALUE_TYPE_NAMES[vt], "value": json_value(vt, v, ends_only)} for k, vt, v in f.metadata
        ],
        "tensors": tensors,
    }


def gguf_expectation_problems(json_path: str, gguf_path: str | None) -> list[str]:
    """Checks a GGUF expectation file (schema version 1) against the schema and, when `gguf_path` is
    given, against `read_gguf` on that file. Real-file expectations (`real_*`) have no file here."""
    problems: list[str] = []
    try:
        with open(json_path, encoding="utf-8") as fh:
            text = fh.read()
        exp = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return [f"{json_path}: cannot read: {e}"]
    if not isinstance(exp, dict):
        return [f"{json_path}: not a JSON object"]
    ok = exp.get("expect") == "ok"
    want = GGUF_OK_KEYS if ok else GGUF_ERROR_KEYS
    if tuple(exp) != want:
        return [f"{json_path}: keys {list(exp)} differ from the schema {list(want)}"]
    if exp["schema_version"] != GGUF_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {exp['schema_version']!r} is not {GGUF_SCHEMA_VERSION}")
    if text != json.dumps(exp, indent=2, ensure_ascii=True, allow_nan=False) + "\n":
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if exp["case"] != stem or not re.fullmatch(r"[a-z0-9_]+", stem):
        problems.append(f"{json_path}: case {exp['case']!r} must equal the file name, [a-z0-9_]")
    if not isinstance(exp["description"], str) or not exp["description"]:
        problems.append(f"{json_path}: empty description")
    if not (isinstance(exp["versions"], dict) and tuple(exp["versions"]) == GGUF_VERSIONS_KEYS):
        problems.append(f"{json_path}: versions must have the keys {list(GGUF_VERSIONS_KEYS)}")
    if not ok:
        e = exp["expect"]
        if not (
            isinstance(e, dict)
            and list(e)[:1] == ["error"]
            and set(e) <= {"error", "key", "tensor"}
            and e["error"] in ERROR_KINDS
            and all(isinstance(e[k], str) for k in e)
        ):
            problems.append(f"{json_path}: expect must be \"ok\" or {{\"error\": <ErrorKind>, optional \"key\", \"tensor\"}}")
        if stem.startswith(REAL_PREFIX):
            problems.append(f"{json_path}: a real file's expectation must be ok")
    else:
        problems += _ok_body_problems(json_path, exp)
    if gguf_path is None or problems:
        return problems
    try:
        with open(gguf_path, "rb") as fh:
            data = fh.read()
    except OSError as e:
        return problems + [f"{gguf_path}: cannot read: {e}"]
    try:
        parsed = read_gguf(data)
    except GgufError as e:
        if ok:
            return problems + [f"{gguf_path}: expected ok, the reference reader says {e}"]
        if e.expect() != exp["expect"]:
            problems.append(f"{gguf_path}: expected {exp['expect']}, the reference reader says {e.expect()} ({e})")
        return problems
    if not ok:
        return problems + [f"{gguf_path}: expected {exp['expect']}, the reference reader accepts the file"]
    body = expectation_body(parsed, data)
    for k, v in body.items():
        if exp[k] != v:
            problems.append(f"{json_path}: {k} differs from the reference reader's view of {os.path.basename(gguf_path)}")
    return problems


def _ok_body_problems(json_path: str, exp: dict[str, Any]) -> list[str]:
    problems = []
    if exp["version"] not in (2, 3):
        problems.append(f"{json_path}: version {exp['version']!r}")
    a = exp["alignment"]
    if not (isinstance(a, int) and 1 <= a <= MAX_ALIGNMENT and a & (a - 1) == 0):
        problems.append(f"{json_path}: alignment {a!r}")
    if not (isinstance(exp["data_offset"], int) and exp["data_offset"] >= HEADER_BYTES):
        problems.append(f"{json_path}: data_offset {exp['data_offset']!r}")
    md = exp["metadata"]
    if not (isinstance(md, list) and all(isinstance(m, dict) and tuple(m) == ("key", "type", "value") for m in md)):
        problems.append(f"{json_path}: metadata entries must be {{\"key\", \"type\", \"value\"}}")
    else:
        for m in md:
            if m["type"] not in VALUE_TYPE_IDS:
                problems.append(f"{json_path}: metadata {m['key']!r} has type {m['type']!r}")
            elif m["type"] == "ARRAY" and not (
                isinstance(m["value"], dict)
                and tuple(m["value"]) == ("element_type", "len", "values")
                and m["value"]["element_type"] in VALUE_TYPE_IDS
                and m["value"]["element_type"] != "ARRAY"
            ):
                problems.append(f"{json_path}: array {m['key']!r} must be {{\"element_type\", \"len\", \"values\"}}")
    ts = exp["tensors"]
    if not (isinstance(ts, list) and all(isinstance(t, dict) and tuple(t) == TENSOR_KEYS for t in ts)):
        problems.append(f"{json_path}: tensor entries must have the keys {list(TENSOR_KEYS)}")
    else:
        for t in ts:
            if t["ggml_type"] not in GGML_IDS or t["shape"] != list(reversed(t["ne"])):
                problems.append(f"{json_path}: tensor {t['name']!r} has an unknown type or a shape that isn't reverse(ne)")
            elif not re.fullmatch(r"[0-9a-f]{64}", str(t["sha256"])):
                problems.append(f"{json_path}: tensor {t['name']!r} has a bad sha256")
            else:
                start, end = t["byte_range"]
                if start != exp["data_offset"] + t["offset"] or end - start != tensor_nbytes(GGML_IDS[t["ggml_type"]], t["ne"]):
                    problems.append(f"{json_path}: tensor {t['name']!r} has a byte_range that doesn't match offset, type and ne")
    return problems


# ---------------------------------------------------------------------------------------------
# Quant sidecar (testing-strategy.md §3.12, schema version 1).

QUANT_SCHEMA_VERSION = 1
QUANT_KERNELS = ("dequantize", "qmatvec", "qmatmul", "qget_rows")
QUANT_SIDECAR_KEYS = (
    "schema_version", "kernel", "case", "description", "ggml_type", "shape", "compute_dtype",
    "tensors", "tolerance", "reference", "notes", "seed", "generator", "versions",
)
QUANT_VERSIONS_KEYS = ("python", "numpy", "gguf", "safetensors")
QUANT_ROLES = ("blocks", "x", "bias", "ids", "expected", "scale")
QUANT_DTYPES = {"u8": "U8", "f32": "F32", "f16": "F16", "bf16": "BF16", "i64": "I64", "i32": "I32"}
SCALE_NAME = "scale_expected"
SUM_RELATIVE = {
    "f32": {"exact": False, "atol": 1e-5, "rtol": 1e-3, "scale": SCALE_NAME},
    "f16": {"exact": False, "atol": 1e-3, "rtol": 1e-2, "scale": SCALE_NAME},
    "bf16": {"exact": False, "atol": 1e-3, "rtol": 1e-2, "scale": SCALE_NAME},
}
EXACT = {"exact": True, "atol": 0.0, "rtol": 0.0}
# Tensors each kernel has, in order: (name, role, required).
KERNEL_TENSORS = {
    "dequantize": (("blocks", "blocks", True), ("expected", "expected", True)),
    "qmatvec": (("blocks", "blocks", True), ("x", "x", True), ("bias", "bias", False),
                ("expected", "expected", True), (SCALE_NAME, "scale", True)),
    "qget_rows": (("blocks", "blocks", True), ("ids", "ids", True), ("expected", "expected", True)),
}
KERNEL_TENSORS["qmatmul"] = KERNEL_TENSORS["qmatvec"]


def quant_layout_problems(json_path: str, sidecar: dict[str, Any], header: dict[str, Any]) -> list[str]:
    """The tensors of a quant case against the schema and against each other: names, roles and order
    per kernel; `blocks` U8 `[rows, row_bytes]` for the sidecar's type and shape; `x`, `bias`,
    `expected` and `scale_expected` shapes and dtypes; and each entry against the safetensors header."""
    problems: list[str] = []
    kernel, compute = sidecar["kernel"], sidecar["compute_dtype"]
    tensors = sidecar["tensors"]
    if not (isinstance(tensors, list) and all(isinstance(t, dict) and tuple(t) == ("name", "role", "dtype", "shape") for t in tensors)):
        return [f"{json_path}: tensors must be a list of {{\"name\", \"role\", \"dtype\", \"shape\"}}"]
    by_name = {t["name"]: t for t in tensors}
    layout = KERNEL_TENSORS[kernel]
    want = [(n, r) for n, r, required in layout if required or n in by_name]
    if [(t["name"], t["role"]) for t in tensors] != want:
        return [f"{json_path}: tensors {[(t['name'], t['role']) for t in tensors]} differ from {want} for {kernel}"]
    for t in tensors:
        info = header.get(t["name"])
        if t["dtype"] not in QUANT_DTYPES or not isinstance(t["shape"], list):
            problems.append(f"{json_path}: tensor {t['name']!r} has dtype {t['dtype']!r}")
        elif info is None or info["dtype"] != QUANT_DTYPES[t["dtype"]] or info["shape"] != t["shape"]:
            problems.append(f"{json_path}: tensor {t['name']!r} is {t['dtype']} {t['shape']} in the sidecar, {info and (info['dtype'], info['shape'])} in the file")
    extra = sorted(set(header) - set(by_name))
    if extra:
        problems.append(f"{json_path}: undeclared tensors {extra}")
    if problems:
        return problems
    rows, row_len = sidecar["shape"]
    blocks = by_name["blocks"]
    rb = row_bytes(sidecar["ggml_type"], row_len) if row_len % block_geometry(sidecar["ggml_type"])[0] == 0 else None
    if rb is None:
        problems.append(f"{json_path}: row length {row_len} is not a multiple of {sidecar['ggml_type']}'s block size")
    elif blocks["dtype"] != "u8" or blocks["shape"] != [rows, rb]:
        problems.append(f"{json_path}: blocks must be u8 [{rows}, {rb}] ({sidecar['ggml_type']}, rows · row_bytes), is {blocks['dtype']} {blocks['shape']}")
    out_dtype = "f32" if kernel == "dequantize" else compute
    expected = by_name["expected"]
    if kernel == "dequantize":
        want_shape = [rows, row_len]
    elif kernel == "qget_rows":
        ids = by_name["ids"]
        if ids["dtype"] not in ("i64", "i32"):
            problems.append(f"{json_path}: ids must be i64 or i32")
        want_shape = ids["shape"] + [row_len]
    else:
        x = by_name["x"]
        if x["dtype"] != compute or len(x["shape"]) != 2 or x["shape"][1] != row_len:
            problems.append(f"{json_path}: x must be {compute} [n, {row_len}], is {x['dtype']} {x['shape']}")
        want_shape = [x["shape"][0] if len(x["shape"]) == 2 else -1, rows]
        if "bias" in by_name and (by_name["bias"]["dtype"] != compute or by_name["bias"]["shape"] != [rows]):
            problems.append(f"{json_path}: bias must be {compute} [{rows}]")
        scale = by_name[SCALE_NAME]
        if scale["dtype"] != "f32" or scale["shape"] != want_shape:
            problems.append(f"{json_path}: {SCALE_NAME} must be f32 {want_shape}")
    if expected["dtype"] != out_dtype or expected["shape"] != want_shape:
        problems.append(f"{json_path}: expected must be {out_dtype} {want_shape}, is {expected['dtype']} {expected['shape']}")
    return problems


def quant_sidecar_problems(json_path: str, read_header: Any) -> list[str]:
    """Checks a quant sidecar (schema version 1) against the schema and its safetensors file.
    `read_header(path)` returns the safetensors header (fixturelib's reader, which raises on a bad
    file); it is passed in so this module stays independent of fixturelib."""
    try:
        with open(json_path, encoding="utf-8") as fh:
            text = fh.read()
        sc = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return [f"{json_path}: cannot read: {e}"]
    if not isinstance(sc, dict) or tuple(sc) != QUANT_SIDECAR_KEYS:
        return [f"{json_path}: keys {list(sc) if isinstance(sc, dict) else sc!r} differ from the schema {list(QUANT_SIDECAR_KEYS)}"]
    problems: list[str] = []
    if sc["schema_version"] != QUANT_SCHEMA_VERSION:
        problems.append(f"{json_path}: schema_version {sc['schema_version']!r} is not {QUANT_SCHEMA_VERSION}")
    if text != json.dumps(sc, indent=2, ensure_ascii=True, allow_nan=False) + "\n":
        problems.append(f"{json_path}: not in canonical form (rerun the generator)")
    stem = os.path.splitext(os.path.basename(json_path))[0]
    if sc["case"] != stem or not re.fullmatch(r"[a-z0-9_]+", stem):
        problems.append(f"{json_path}: case {sc['case']!r} must equal the file name, [a-z0-9_]")
    kernel = sc["kernel"]
    if kernel not in QUANT_KERNELS or kernel != os.path.basename(os.path.dirname(json_path)):
        return problems + [f"{json_path}: kernel {kernel!r} must be one of {list(QUANT_KERNELS)} and equal the directory name"]
    t = sc["ggml_type"]
    if t not in GGML_IDS or GGML_TYPES[GGML_IDS[t]][3] not in (("native", "fallback") if kernel == "dequantize" else ("native",)):
        return problems + [f"{json_path}: ggml_type {t!r} is not a {'native or fallback' if kernel == 'dequantize' else 'native'} type"]
    if not stem.startswith(t.lower() + "_"):
        problems.append(f"{json_path}: the case name must start with {t.lower()}_")
    shape = sc["shape"]
    if not (isinstance(shape, list) and len(shape) == 2 and all(isinstance(d, int) and not isinstance(d, bool) and d >= 1 for d in shape)):
        return problems + [f"{json_path}: shape must be [rows, row_len] with positive ints"]
    compute = sc["compute_dtype"]
    if compute not in ("f32", "f16", "bf16") or (kernel == "dequantize" and compute != "f32"):
        problems.append(f"{json_path}: compute_dtype {compute!r} (dequantize: f32)")
        return problems
    want_tol = EXACT if kernel in ("dequantize", "qget_rows") else SUM_RELATIVE[compute]
    if sc["tolerance"] != want_tol or list(sc["tolerance"]) != list(want_tol):
        problems.append(f"{json_path}: tolerance {sc['tolerance']!r}, the spec says {want_tol!r}")
    if not (isinstance(sc["seed"], int) and not isinstance(sc["seed"], bool) and sc["seed"] >= 0):
        problems.append(f"{json_path}: seed {sc['seed']!r}")
    if not (isinstance(sc["versions"], dict) and tuple(sc["versions"]) == QUANT_VERSIONS_KEYS):
        problems.append(f"{json_path}: versions must have the keys {list(QUANT_VERSIONS_KEYS)}")
    for k in ("description", "reference"):
        if not isinstance(sc[k], str) or not sc[k]:
            problems.append(f"{json_path}: empty {k}")
    st_path = os.path.splitext(json_path)[0] + ".safetensors"
    try:
        header = read_header(st_path)
    except Exception as e:  # noqa: BLE001 - the reader's own error type, reported as a problem
        return problems + [str(e)]
    return problems + quant_layout_problems(json_path, sc, header)


# ---------------------------------------------------------------------------------------------
# Shared by gen_quant.py and gen_gguf.py.


def pinned_versions(requirements: str) -> dict[str, str]:
    """`name -> version` of every `name==version` line of a requirements file (names lower case)."""
    pins = {}
    with open(requirements, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line.strip())
            if m:
                pins[m.group(1).lower()] = m.group(2)
    return pins


def case_seed(*parts: str) -> int:
    """The seed of a case, derived from its path (`kernel/case`): the first 4 bytes of its SHA-256.
    Stable across runs and platforms, different for every case name."""
    return int.from_bytes(hashlib.sha256("/".join(parts).encode()).digest()[:4], "little")
