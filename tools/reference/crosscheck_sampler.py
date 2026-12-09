#!/usr/bin/env python3
"""One-time cross-check of the sampler reference against llama.cpp (docs/testing-strategy.md §3.15).

    python tools/reference/crosscheck_sampler.py --llama-cpp ../llama.cpp

Evidence, not a test and not the reference: for every `standard` run of the committed sampler
cases that draws (temperature > 0, no error), it compares the candidates gen_sampler.py's
`sample()` leaves after step 7 of pipelines.md §2.5 with what llama.cpp's own samplers at the
reference commit leave (penalties, top-k, top-p, min-p, temperature, through
llamacpp_sampler.cpp), and the probabilities of the survivors (softmax of the final logits: f64 in
the reference, f32 logits in llama.cpp). The draws differ by design (Polypous's generator vs
llama.cpp's `dist`), so the chosen ids are not compared. Prints a summary per case.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gen_sampler as gs  # noqa: E402
import gen_tokenizer as gt  # noqa: E402  (llama.cpp's commit, CMake flags and build)

PROGRAM = "llamacpp_sampler"
SOURCE = os.path.join(HERE, "llamacpp_sampler.cpp")


def build(llama: str) -> str:
    commit = gt.llama_cpp_commit(llama)
    if commit != gt.LLAMA_CPP_COMMIT:
        raise SystemExit(f"error: {llama} is at {commit}, the reference commit is {gt.LLAMA_CPP_COMMIT}")
    b = os.path.join(llama, gt.BUILD_DIR)
    gt.run(["cmake", "-S", llama, "-B", b, *gt.CMAKE_FLAGS])
    gt.run(["cmake", "--build", b, "-j", str(os.cpu_count() or 2), "--target", "llama"])
    exe = os.path.join(b, PROGRAM)
    gt.run([os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-I", os.path.join(llama, "include"),
            "-I", os.path.join(llama, "ggml", "include"), "-I", os.path.join(llama, "vendor"), SOURCE, "-o", exe,
            *[os.path.join(b, lib) for lib in gt.LIBS], "-fopenmp", "-lpthread", "-ldl"])
    return exe


def bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def probs(pairs: list[tuple[int, float]]) -> dict[int, float]:
    m = max(l for _, l in pairs)
    w = {i: math.exp(l - m) for i, l in pairs}
    s = sum(w.values())
    return {i: x / s for i, x in w.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-cpp", required=True)
    args = ap.parse_args(argv)
    exe = build(args.llama_cpp)
    for case in gs.cases():
        items = []
        for run in case.runs:
            p = run.params
            if run.sampler != "standard" or p["temperature"] == 0:
                continue
            surv: list[tuple[int, float]] = []
            try:
                gs.sample(case.logits, case.tokens, run.sampler, p, run.seed, run.step, survivors=surv)
            except gs.SamplerError:
                continue
            items.append((run, surv))
        if not items:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            rq, out = os.path.join(tmp, "rq.json"), os.path.join(tmp, "out.json")
            with open(rq, "w") as fh:
                json.dump({"runs": [{"logits_bits": [bits(x) for x in case.logits], "tokens": case.tokens, **run.params}
                                    for run, _ in items]}, fh)
            gt.run([exe, rq, out])
            res = json.load(open(out))["results"]
        same, diff, worst = 0, [], 0.0
        for (run, surv), got in zip(items, res):
            theirs = [(i, struct.unpack("<f", struct.pack("<I", b))[0]) for i, b in got]
            if {i for i, _ in surv} != {i for i, _ in theirs}:
                diff.append(f"{run.name} (ours {len(surv)}, llama.cpp {len(theirs)})")
                continue
            same += 1
            a, b = probs(surv), probs(theirs)
            worst = max(worst, max(abs(a[i] - b[i]) for i in a))
        print(f"{case.name}: same candidates in {same} of {len(items)} runs, largest probability difference {worst:.2e}"
              + (f"; different candidates: {', '.join(diff)}" if diff else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
