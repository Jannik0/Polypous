#!/usr/bin/env python3
"""One-time cross-check of gguf-py's dequantization against ggml's C code (owner decision D4).

    python tools/reference/crosscheck_ggml.py --llama-cpp /path/to/llama.cpp

Builds `ggml/src/ggml-quants.c` of a llama.cpp checkout at the reference commit (75bfc7d, the commit
of docs/specs/formats.md §2) as a shared library, twice: with `-O2`, and with `-O2 -march=native
-ffp-contract=fast` (which lets the compiler contract `d * q - m` into FMAs). It then dequantizes the
block bytes of every committed fixture in fixtures/small/quant/ (all four kernels) with ggml's
`dequantize_row_<type>` through ctypes and compares the result with gguf-py 0.19.0's
`gguf.quants.dequantize`, bit for bit, any NaN matching any NaN, and, for the `dequantize` cases,
with the committed expected values. NaN payloads that differ are counted and reported, not failed
(quantization.md §2.2: payloads are not specified).

This is not a CI step: it needs a C compiler, the llama.cpp sources (outside the checkout) and the
pinned Python environment (numpy, gguf). The commands and the last result are in README.md.
Exit status 0 if every value matches.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixturelib  # noqa: E402
import ggmllib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
QUANT = os.path.join(REPO, "fixtures", "small", "quant")
REFERENCE_COMMIT = "75bfc7de2e3ef91254aae7dac51a382465b66e76"
BUILDS = {"O2": ["-O2"], "O2-native-contract": ["-O2", "-march=native", "-ffp-contract=fast"]}

# ggml symbols that ggml-quants.c references outside the dequantizers (quantization, validation).
# The dequantizers never call them; the stubs only let the library link.
STUBS = r"""
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "ggml_abort %s:%d\n", file, line); abort(); }
size_t ggml_row_size(int type, long long ne) { (void) type; (void) ne; abort(); }
const char * ggml_type_name(int type) { (void) type; return "?"; }
size_t ggml_type_size(int type) { (void) type; abort(); }
"""


def c_name(type_name: str) -> str:
    """ggml's function suffix: lower case, except the `_K` of the k-quants."""
    s = type_name.lower()
    return s[:-2] + "_K" if s.endswith("_k") else s


def build(llama: str, out_dir: str, flags: list[str], cc: str) -> str:
    src = os.path.join(llama, "ggml", "src")
    stubs = os.path.join(out_dir, "stubs.c")
    with open(stubs, "w") as f:
        f.write(STUBS)
    lib = os.path.join(out_dir, f"libggml-quants{'-'.join([''] + [x.strip('-') for x in flags])}.so")
    cmd = [cc, *flags, "-fPIC", "-shared", "-std=gnu11", f"-I{os.path.join(llama, 'ggml', 'include')}", f"-I{src}",
           f"-I{os.path.join(src, 'ggml-cpu')}", os.path.join(src, "ggml-quants.c"), stubs, "-o", lib, "-lm"]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return lib


def load_blocks(json_path: str) -> tuple[dict, bytes, int]:
    """The sidecar, the `blocks` bytes and the number of elements of a quant fixture."""
    with open(json_path, encoding="utf-8") as f:
        sc = json.load(f)
    st = os.path.splitext(json_path)[0] + ".safetensors"
    header = fixturelib.read_safetensors_header(st, {"U8": 1})
    with open(st, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        f.seek(8 + n)
        data = f.read()
    a, b = header["blocks"]["data_offsets"]
    rows, row_len = sc["shape"]
    return sc, data[a:b], rows * row_len


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama-cpp", required=True, help="a llama.cpp checkout at the reference commit")
    parser.add_argument("--cc", default="cc", help="C compiler (default: cc)")
    args = parser.parse_args(argv)
    import gguf
    import gguf.quants
    import numpy as np

    head = subprocess.run(["git", "-C", args.llama_cpp, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"llama.cpp at {head or '(not a git checkout)'}; gguf {__import__('importlib.metadata').metadata.version('gguf')}, numpy {np.__version__}")
    if head != REFERENCE_COMMIT:
        print(f"error: expected the reference commit {REFERENCE_COMMIT}", file=sys.stderr)
        return 2
    cases = sorted(glob.glob(os.path.join(QUANT, "*", "*.json")))
    if not cases:
        print(f"error: no fixtures in {QUANT}", file=sys.stderr)
        return 2
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for label, flags in BUILDS.items():
            lib = ctypes.CDLL(build(args.llama_cpp, tmp, flags, args.cc))
            per_type: dict[str, list[int]] = {}
            for path in cases:
                sc, blocks, k = load_blocks(path)
                t = sc["ggml_type"]
                fn = getattr(lib, f"dequantize_row_{c_name(t)}")
                fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
                fn.restype = None
                out = (ctypes.c_float * k)()
                fn(blocks, out, k)
                c_vals = np.frombuffer(out, dtype=np.float32).copy()
                raw = np.frombuffer(blocks, dtype=np.uint8).reshape(sc["shape"][0], -1)
                with np.errstate(all="ignore"):
                    py_vals = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[t]).reshape(-1)
                both_nan = np.isnan(c_vals) & np.isnan(py_vals)
                same = both_nan | (c_vals.view(np.uint32) == py_vals.view(np.uint32))
                payload = both_nan & (c_vals.view(np.uint32) != py_vals.view(np.uint32))
                stats = per_type.setdefault(t, [0, 0, 0, 0])
                stats[0] += k
                stats[1] += int((~same).sum())
                stats[2] += int(payload.sum())
                if sc["kernel"] == "dequantize":
                    exp_name = "expected"
                    st = os.path.splitext(path)[0] + ".safetensors"
                    header = fixturelib.read_safetensors_header(st, {"U8": 1})
                    with open(st, "rb") as f:
                        n = int.from_bytes(f.read(8), "little")
                        f.seek(8 + n)
                        data = f.read()
                    a, b = header[exp_name]["data_offsets"]
                    committed = np.frombuffer(data[a:b], dtype=np.float32)
                    ok = (np.isnan(committed) & np.isnan(c_vals)) | (committed.view(np.uint32) == c_vals.view(np.uint32))
                    stats[3] += int((~ok).sum())
            print(f"\nbuild {label}: type, values compared, mismatches vs gguf-py, NaN payload differences, mismatches vs committed expected")
            for t in sorted(per_type, key=lambda n: ggmllib.GGML_IDS[n]):
                total, bad, payload, bad_committed = per_type[t]
                print(f"  {t:8s} {total:8d} {bad:4d} {payload:6d} {bad_committed:4d}")
                failures += bad + bad_committed
            print(f"  {len(per_type)} types, {sum(v[0] for v in per_type.values())} values")
    print("\nresult:", "all values match" if failures == 0 else f"{failures} mismatches")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
