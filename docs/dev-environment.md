# Development Environment

Setup for the reference machine (Windows 11 + Debian dual boot, RTX 3060 Laptop). Exact versions
are pinned in M0: Rust 1.99.1 in `rust-toolchain.toml`, Burn 0.22.1 and CubeCL 0.11.3 in the workspace
`Cargo.toml` ([ADR-0007](adr/0007-burn-version-pinning.md), which also lists the sources for the GPU
requirements below).

## Required (all platforms)

| Tool | Purpose |
|---|---|
| **Rust** via [rustup](https://rustup.rs) | The toolchain pinned in `rust-toolchain.toml` is installed automatically |
| **Git** | — |
| **Python 3.14** | Generating and checking reference fixtures only (`tools/reference/`, see [below](#python-reference-environment)), never needed at runtime. The CI helper scripts and the fixture tooling tests need only Python 3.12+ and its standard library |

## GPU backends (optional, for GPU tests)

| Backend | Windows | Debian |
|---|---|---|
| **Vulkan** | Comes with NVIDIA/Intel drivers. [Vulkan SDK](https://vulkan.lunarg.com/) for validation layers is recommended | `mesa-vulkan-drivers`, `vulkan-tools` (`vulkaninfo`); NVIDIA proprietary driver for the dGPU. Validation layers: `vulkan-validationlayers` |
| **CUDA** | NVIDIA driver. CUDA Toolkit 11.4–13.4 optional (only `nvcc` is used, at build time; reference machine: 13.2) | NVIDIA driver; CUDA Toolkit 11.4–13.4 from NVIDIA's Debian repository optional, as on Windows |
| **Metal** | — | — (macOS only, not available on the reference machine) |

**Vulkan requirements:** a Vulkan loader and the GPU driver's ICD, Vulkan ≥ 1.1. For the fast
SPIR-V path the device also needs `vulkanMemoryModel` (device scope) and `bufferDeviceAddress`
(standard in Vulkan 1.2+ drivers). Other devices fall back to WGSL. Nothing Vulkan-specific is
needed to *build* with `--features vulkan`.

**CUDA requirements:**

- *Build:* no CUDA toolkit needed. But the first `--features cuda` build **downloads a prebuilt LLVM
  bundle (~45 MB) from GitHub** (`tracel-llvm-bundler`, used by CubeCL to compile CUDA kernels) and
  links it statically. Behind a TLS-intercepting proxy that download fails. Pre-fill the cache as
  described in [ADR-0007's follow-up notes](adr/0007-burn-version-pinning.md#follow-up-notes).
  If `nvcc` is on `PATH`, cudarc uses bindings for its version, otherwise the newest supported one
  (13.4). `CUDARC_CUDA_VERSION=13020` selects the 13.2 bindings without `nvcc`. NVIDIA's Debian
  packages install the toolkit under `/usr/local/cuda-<version>` without putting `nvcc` on `PATH`,
  so set `CUDARC_CUDA_VERSION` when the installed toolkit is not 13.4.
- *Run:* only the NVIDIA driver (`libcuda.so` / `nvcuda.dll`), loaded at runtime. Kernels are
  compiled to PTX with the bundled LLVM, so NVRTC and the rest of the CUDA Toolkit are not needed
  to run (confirmed on the reference machine on Windows and Debian, see ADR-0007's follow-up
  notes). Toolkit versions 11.4–13.4 are supported.
- Without a driver, a `cuda` build starts, finds no CUDA devices and says why, for example
  `cuda: compiled in, but no device found: the driver library libcuda.so.1 is not installed`
  (checked on Linux by hiding `libcuda`; on Windows approximated with `CUDA_VISIBLE_DEVICES=-1`,
  since `nvcuda.dll` can't be hidden without admin rights).

Smoke test for a backend (runs a 2×2 matmul on the first device found, or reports that there is none):

```bash
cargo run -p polypous-backend --example burn_smoke --features cuda -- cuda
```

```bash
cargo run -p polypous-backend --example burn_smoke --features vulkan -- vulkan
```

Check with:

```bash
nvidia-smi
```

```bash
vulkaninfo --summary
```

What Polypous detects, with isolated probing and the probe cache (the `GPU` column groups rows that
are one physical card):

```bash
cargo run -p polypous-cli --features cuda,vulkan -- devices
```

Add `RUST_LOG=polypous=info` to see prober starts and cache hits, `--json --report` for the full
probe report, and `--probe-cache-dir <dir>` for a cold run without touching the default cache.
After `cargo test`, run `cargo build -p polypous-cli --features cuda,vulkan` again before using
`target/debug/polyp`: the test build contains the prober's fault injection.

## GPU tests

One command runs every crate's GPU tests (`#[ignore = "gpu"]`) on the reference machine:

```bash
cargo test --workspace --features polypous-cli/cuda,polypous-cli/vulkan --no-fail-fast -- --include-ignored --skip mnist --skip llm
```

`--no-fail-fast` runs every test binary: without it, cargo stops after the first one that fails (on `cuda:0` that is `llm_tiny`'s known #64 cases), and most crates' GPU tests don't run. `--skip llm` leaves out the real-model tests (`#[ignore = "llm"]`, below). `--skip mnist` leaves out the `#[ignore = "mnist"]` training tests (testing-strategy.md §3.8). They
need the MNIST data and minutes of training per run, and a debug build is about 18 times slower, so
they run on their own, in a release build, after `python tools/reference/fetch_fixtures.py
mnist-train mnist-test`:

```bash
cargo test --release -p polypous -p polypous-cli -- --ignored mnist
```

The reference losses on every GPU device (Vulkan within `rtol = 1e-3`, CUDA reported only;
testing-strategy.md §3.8) need a GPU feature, which the command above doesn't set:

```bash
cargo test --release -p polypous --features polypous/cuda,polypous/vulkan --test mnist -- --ignored mnist_reference_losses_on_gpus
```

**Real-model tests** (`#[ignore = "llm"]`, all named `llm_*`, so `-- --ignored llm` runs exactly them
and `--skip llm` skips them; testing-strategy.md §3.13, §3.16, #151). Unlike the tiny-model tests,
they **fail** when their model is missing, with a message saying how to get it:

| Test | Model | Needs |
|---|---|---|
| `llm_llama3_8b_matches_llama_cpp_on_the_cpu`, `…_on_gpus` (`tests/llama3_8b.rs`, the M3 exit test) | Llama-3-8B-Instruct Q4_K_M, `python tools/reference/fetch_fixtures.py tokenizer-llama3-model.gguf` (4.9 GB) | CPU: 4.5 GiB peak resident (the mapped file included) and about 95 s in a release build on 4 vCPUs. GPU: one device at a time |
| `llm_llama3_8b_hf_weights_validate` (`tests/llama3_8b.rs`) | `POLYPOUS_LLAMA3_8B_HF_DIR`: a local directory of `meta-llama/Meta-Llama-3-8B-Instruct` (config, the safetensors shards and their index, tokenizer files; gated, about 16 GB) | Reads headers only, computes nothing |
| `llm_llama32_1b_matches_transformers_on_the_cpu`, `…_on_gpus` (`tests/llama32_1b.rs`) | `POLYPOUS_LLAMA32_1B_DIR`: a local directory of `meta-llama/Llama-3.2-1B` (the one `gen_llama32_ref.py` used; gated) | About 5 GB of RAM or device memory (BF16 widened to f32); on a 6 GB GPU an `OutOfMemory` is reported as `out_of_memory`, not a failure (#151 D5) |

```bash
cargo test --release -p polypous --test llama3_8b -- --ignored --exact llm_llama3_8b_matches_llama_cpp_on_the_cpu --nocapture
export POLYPOUS_LLAMA3_8B_HF_DIR=… POLYPOUS_LLAMA32_1B_DIR=…   # PowerShell: $env:POLYPOUS_LLAMA32_1B_DIR = "…"
cargo test --release -j 2 -p polypous --features polypous/cuda,polypous/vulkan --no-fail-fast -- --ignored llm --nocapture
```

`--no-fail-fast` matters here: without it cargo stops at the first failing test binary, and
`llama32_1b`'s expected miss on `cuda:0` (#64) would keep `llama3_8b`, the M3 exit test, from running
(#155).

A test binary runs one model at a time (its tests share a lock), and each device's model is closed
before the next device opens. `nightly.yml` runs the 8B CPU test every day (testing-strategy.md §5).

Each crate gates its GPU tests on its **own** backend features. They are forwarded down the
dependency chain, `polypous-cli` → `polypous` → `polypous-runtime` → `polypous-backend`, so naming
the CLI's features enables them in all four crates, and in a workspace build cargo compiles every
crate's tests with them. (Cargo can't forward a feature upwards: `--features polypous/vulkan` alone
skips the CLI's GPU test, and `--features polypous-backend/vulkan` runs only the backend's.) Add
`--no-fail-fast` before the `--` to see every failing test binary, and `--nocapture` after it for
the per-device `SUMMARY` lines. For Vulkan on lavapipe only (as in CI and the cloud sessions), use
`--features polypous-cli/vulkan` with the variables in the [Debian notes](#debian-notes).

**Finding `SUMMARY` and `SKIP` lines in a log:** search by substring (`grep -o 'SUMMARY .*'`,
`Select-String 'SUMMARY '`), not by line start (`^SUMMARY`). With `--nocapture`, libtest writes
`test … ok` to stdout and the tests write their lines to stderr, and in one log the two interleave,
so a line can start in the middle of another (`test cpu::core_rsqrt ... okSUMMARY grad core.where
cpu …`; #121).

**Memory:** a debug build of the whole workspace with GPU features needs about **5 GB per `rustc`
process** at its peak. With the default parallelism, a 16 GB machine runs out of memory: on Windows
(16 GB RAM, 7 GB page file) three such processes made the system report "virtual memory low", and
the build failed with random errors such as `E0786` ("found invalid metadata files"), `E0463`
("can't find crate") or other "metadata" errors. On 16 GB machines build GPU features with
**`-j 2`** (`cargo test -j 2 --workspace …`) or set `CARGO_BUILD_JOBS=2`.

## Windows notes

- Use the MSVC toolchain (`x86_64-pc-windows-msvc`). Install "Desktop development with C++" from the Visual Studio Build Tools.
- Optimus: for CUDA nothing is needed. For Vulkan, both GPUs are listed, and Polypous picks the discrete one.
- Long paths: `git config --global core.longpaths true`.

## Debian notes

- `build-essential pkg-config`, and `vulkan-tools` for `vulkaninfo`. (`libssl-dev` is not needed:
  nothing in `Cargo.lock` links OpenSSL.)
- `mesa-vulkan-drivers` provides the Intel driver (ANV) **and** lavapipe (llvmpipe), and Vulkan always
  lists lavapipe next to the real GPUs (as `vulkan:cpu:0`). **On Debian 13 (Mesa 25.0.7, LLVM 19)
  lavapipe crashes the process (SIGSEGV) on its first compute work**. Polypous therefore lists
  software rasterizers but does not open or probe them unless the caller opts in
  (`software_rasterizers`, placement.md §1; issue #21), and the GPU tests skip them the same way, so
  `polyp devices` works on a stock install without any `VK_DRIVER_FILES` workaround: `vulkan:cpu:0`
  is shown as skipped. (Mesa 25.2.8 lavapipe on Ubuntu, as in CI and the cloud sessions, works.)
- The backend GPU tests run in parallel on a stock install (no `--test-threads=1`, no
  `VK_DRIVER_FILES`). Enumerating Vulkan devices while another thread computes on a Vulkan GPU used
  to crash the process here, because the Vulkan loader loads and unloads Mesa's device-less ICDs on
  every enumeration; Polypous now enumerates each backend once per process (#26, placement.md §1
  "When enumeration happens"). The first open of a Vulkan device still enumerates once inside
  CubeCL, which crashed parallel debug test runs here (M2-13, #118); since #118 the backend opens
  every Vulkan device (but skipped software rasterizers) on the first Vulkan open in the process,
  so the tests need no pre-open of their own (placement.md §1, "Remaining window").
- For Vulkan software-driver testing (as in CI), select lavapipe alone with `VK_DRIVER_FILES`
  pointing at `lvp_icd.*.json` (for example `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`)
  **and** set the test-only variable `POLYPOUS_TEST_SOFTWARE_VULKAN=1`, so the GPU tests open and
  test it instead of skipping it.
- A first `--features vulkan` or `--features cuda` build compiles wgpu/CubeCL and takes several
  minutes (about 3.5 min for `vulkan` on a 4-vCPU cloud VM). The default `cpu` build is much lighter.
- **Disk space:** each debug test binary with `cuda` or `vulkan` is about 1.2 GB on Linux (debug info
  inside the binary), and every feature set builds its own. Running the CPU, GPU and smoke checks
  filled `target/` with about 17 GB. Plan for 20 GB, or run `cargo clean` between feature sets.

## Python reference environment

Only needed to generate or check reference fixtures ([testing-strategy.md §3](testing-strategy.md#3-reference-fixtures)).
The committed fixtures are generated with **Python 3.14** and the versions pinned in
[`tools/reference/requirements.txt`](../tools/reference/requirements.txt) (CPU-only PyTorch,
`safetensors`, `numpy`, and `gguf` (gguf-py, MIT) for the quantization and GGUF fixtures with its
dependencies `PyYAML`, `requests` and `tqdm`; `transformers`, `tokenizers` and `sentencepiece`
with their dependencies for the tiny LLM test models and the tokenizer fixtures, and `jinja2` and
`markupsafe` (BSD-3-Clause), which render the chat templates). The generators refuse to run with other versions.

With [uv](https://docs.astral.sh/uv/) (fetches Python 3.14 if needed):

```bash
uv venv --python 3.14 tools/reference/.venv
# Linux:   source tools/reference/.venv/bin/activate
# Windows: tools\reference\.venv\Scripts\activate
uv pip install --index-strategy unsafe-best-match -r tools/reference/requirements.txt
```

Without uv: `py -3.14 -m venv tools/reference/.venv` (Windows) or `python3.14 -m venv
tools/reference/.venv` (Linux), activate it, then `pip install -r tools/reference/requirements.txt`.

`requirements.txt` adds PyTorch's CPU wheel index (`https://download.pytorch.org/whl/cpu`) with
`--extra-index-url` and pins `torch==X.Y.Z+cpu`. The `+cpu` version exists only on that index, so
pip and uv can't pick a CUDA build from PyPI by accident, and the same file works on Linux (x86-64)
and Windows (x64). PyTorch publishes no `+cpu` wheels for macOS. That index's links point to
`download-r2.pytorch.org`, so a firewall or proxy must allow that host as well as
`download.pytorch.org`. PyTorch's index also carries older copies of some PyPI packages (`requests`,
`tqdm`); uv uses only the first index that has a package unless `--index-strategy unsafe-best-match`
lets it pick the pinned version from PyPI. pip needs no option: it considers every index.

Then, from the repository root:

```bash
python tools/reference/gen_ops.py            # regenerate fixtures/small/ops/
python tools/reference/gen_ops.py --check    # compare with the committed fixtures
python tools/reference/gen_grads.py          # regenerate fixtures/small/grads/ (gradient cases)
python tools/reference/gen_grads.py --check
python tools/reference/gen_quant.py --check  # fixtures/small/quant/ (numpy, safetensors, gguf; no PyTorch)
python tools/reference/gen_gguf.py --check   # fixtures/small/gguf/ (needs llama.cpp's vocabulary files: fetch_fixtures.py)
python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --check   # fixtures/small/llm/ and the fixtures-llm-tiny-v1 and -v2 files
python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp --check  # fixtures/small/tokenizer/ and the fixtures-tokenizer-v1 files
python tools/reference/gen_llama3_8b_ref.py --llama-cpp ../llama.cpp --check   # fixtures/small/llama3_8b/ (the 8B model, about 10 minutes)
python tools/reference/gen_sampler.py --check  # fixtures/small/sampler/ (standard library only)
python -m unittest discover -s tools/reference -v
```

`gen_llm_tiny.py` also needs a llama.cpp checkout at the reference commit outside the repository,
CMake and a C++ compiler; it builds llama.cpp itself (tools/reference/README.md, "Tiny LLMs and
llama.cpp"). It and `gen_llama32_ref.py` pin PyTorch's and MKL's kernel choice and thread count
themselves (testing-strategy.md §3.13) and refuse to run if the shell sets `ATEN_CPU_CAPABILITY`,
`MKL_CBWR`, `OMP_NUM_THREADS` or `MKL_NUM_THREADS` to other values. Measured in the cloud (4 vCPU,
16 GB) for all six models: about 3.5 minutes after llama.cpp's first build (about 3.5 minutes on its
own), peak 720 MiB resident; it trains the v2 models' SentencePiece tokenizers with the pinned
`sentencepiece` itself. `gemma2_swa`'s llama.cpp references depend on the C library's tanhf and
are written and compared only on the reference machine's (glibc 2.41, Debian 13): elsewhere the
generator leaves them as committed and `--check` doesn't compare them (testing-strategy.md §3.13).

`gen_llama3_8b_ref.py` (the M3 exit reference, testing-strategy.md §3.16) uses the same llama.cpp
build and PyTorch configuration, and the model file of the manifest entry
`tokenizer-llama3-model.gguf` (4.9 GB on disk, `fetch_fixtures.py tokenizer-llama3-model.gguf`).
Measured in the cloud (4 vCPU, 16 GB): 9 to 12 minutes, llama.cpp 100 to 225 s for the 12 candidate
prompts and the f64 reference about 11 to 13 s per layer; the largest process, the f64 run, peaks at
7.9 GiB resident including the memory-mapped model file's pages, so it fits a 16 GB machine with
other work closed. Without the gated `tokenizer-llama3-tokenizer.json` in `fixtures/cache/`, pass
`--skip-hf-tokenizer` (the output is the same; the comparison with the HF tokenizer is skipped).

`gen_tokenizer.py` builds llama.cpp the same way and needs network access to the Hugging Face Hub
(tools/reference/README.md, "Tokenizers and chat templates"). The Llama 3 and Gemma 2 HF files are
gated: when they aren't in `fixtures/cache/tokenizer/` yet, set `HF_TOKEN` to the token of a Hub
account that accepted those models' licenses. The generator sends it only to `huggingface.co`, never
to a redirect target, and never writes it anywhere. Read it without echoing it (for example
`read -rs HF_TOKEN && export HF_TOKEN`), so it stays out of the shell history.

## Cloud environments for agents

Agents can run in a cloud harness. This section describes Claude Code's cloud sessions
(claude.ai/code, the Claude apps, or `claude --cloud`), the one used so far; another harness needs
the same network access and setup. A Claude Code cloud session is an Ubuntu 24.04 VM with **4 vCPUs, 16 GB RAM, 30 GB disk and no GPU**. Rust and
Python are pre-installed.

**One-time setup**

1. Install the Claude GitHub App on the repository (github.com/apps/claude). Sessions need it to
   push (and, while the repository was private, to clone). Auto-fix on PRs also depends on it.
2. Create a cloud environment:
   - **Network access:** *Custom*, keeping the default (Trusted) list, which covers crates.io,
     rustup, PyPI, GitHub and Ubuntu apt. Add `huggingface.co`, `*.hf.co` (test models),
     `download.pytorch.org` and `download-r2.pytorch.org` (CPU-only PyTorch for fixture generation).
   - **Setup script:** the contents of [`tools/cloud/setup.sh`](../tools/cloud/setup.sh).
   - **Environment variables:** none needed. Never put secrets there: everyone using the environment can read them.

**What cloud agents can and cannot verify**

| Works in the cloud | Needs the reference machine |
|---|---|
| Building, fmt, clippy, all CPU tests | CUDA tests |
| Vulkan tests on lavapipe (software, slow) | Real-GPU Vulkan tests (NVIDIA + Intel iGPU) |
| Parsers, IR, planner logic, CPU kernels, tokenizers | Model-level and placement scenarios (7B / 30B models) |

Cloud agents state in their PR which backends they ran (normally CPU + lavapipe). The owner, or a
local session on the reference machine, runs the GPU tests before merging changes to backend or kernel code.
