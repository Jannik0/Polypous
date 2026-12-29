# Reference fixture generators

Python scripts that produce ground-truth fixtures from established implementations (PyTorch,
transformers, diffusers, gguf-py, librosa, llama.cpp). Layout, sidecar schema and tolerances:
[docs/testing-strategy.md §3](../../docs/testing-strategy.md#3-reference-fixtures).

Rules:
- Deterministic: fixed seeds, pinned library versions (`requirements.txt`), recorded in each sidecar.
- Output: `*.safetensors` + `*.json` into `fixtures/small/<area>/` (small) or a manifest entry (large).
- Python is a development dependency only. Nothing in Polypous runs Python.

Setup: [docs/dev-environment.md](../../docs/dev-environment.md#python-reference-environment)
(Python 3.14, `pip install -r tools/reference/requirements.txt`).

| File | Purpose |
|---|---|
| `gen_ops.py` | Op fixtures in `fixtures/small/ops/<op>/<case>.{safetensors,json}`, from PyTorch |
| `gen_grads.py` | Gradient fixtures in `fixtures/small/grads/<op>/<case>.{safetensors,json}` (op sidecar schema 2), from PyTorch autograd |
| `gen_models.py` | End-to-end model fixtures in `fixtures/small/models/<model>/` (graph, weights, cases), from PyTorch modules |
| `gen_training.py` | Initial-value fixtures in `fixtures/small/init/<kind>/<case>` (from `polyrng.py`) and training-mode graph fixtures in `fixtures/small/training/<model>/` (model case schema 2: outputs, running statistics, dropout masks, gradients of the trainable params), from PyTorch in f64 (testing-strategy.md §3.9, §3.10) |
| `gen_train.py` | Training component fixtures in `fixtures/small/train/<component>/<case>` (testing-strategy.md §3.7): `optimizer.sgd`/`adam`/`adamw` (3 steps, PyTorch's own f32 results, checked against training.md §3.1's op sequence without FMA in NumPy f32), `gradient_clip` (f64 rounded once), `schedule.<kind>` (`lr(k)` from PyTorch's schedulers, sidecar only) and `loss.mse`/`cross_entropy`/`binary_cross_entropy` (value and gradient in f64 rounded once, checked against training.md §3.3's formulas; class indices stored as `I64`) |
| `polyrng.py` | Standard library only: a Python implementation of the Polypous generator (graph-ir.md §3.1.12: streams, `u24`, `U`, `N`, dropout masks) and of the initial values of every `init` kind (§2.4.1), written from the spec; tested against the spec's known values and testing-strategy.md §3.8's statistics (`test_polyrng.py`) |
| `convert_mnist.py` | Converts MNIST (the four IDX `.gz` files from a public mirror, each checked against a pinned SHA-256) into the `mnist-train` and `mnist-test` safetensors files of `fixtures/manifest.json` (`image` F32 `[N, 1, 28, 28]` = byte / 255, `label` I64 `[N]`), byte-for-byte deterministic; `--check` compares with the manifest. NumPy and safetensors, no PyTorch |
| `gen_mnist.py` | The MNIST training test's fixtures in `fixtures/small/mnist/` (testing-strategy.md §3.8): the CNN graph and config, the reference graph and config, the reference's initial weights (`polyrng.py`) and the first 10 training losses and an inference loss from PyTorch in f64. Needs the MNIST cache |
| `gen_quant.py` | Quantized-kernel fixtures in `fixtures/small/quant/<kernel>/<case>.{safetensors,json}` (testing-strategy.md §3.12, quant sidecar schema 1): `dequantize` for the 4 native and 19 fallback types (gguf-py 0.19.0 as the bit-exact reference; for the native types also quantization.md §2.3's formulas, implemented from the spec's text, which must agree bit for bit), `qmatvec`/`qmatmul` (f64 reference with `math.fsum`, `scale_expected = Σ\|w·x\|`, checked against NumPy f32 and §5.2's scalar accumulation) and `qget_rows`. numpy, safetensors and gguf; no PyTorch |
| `gen_gguf.py` | GGUF reader test files in `fixtures/small/gguf/<case>.{gguf,json}` (§3.12, GGUF expectation schema 1): valid files written with gguf-py's `GGUFWriter` (cross-checked byte for byte with `ggmllib.build_gguf`) or the byte-level writer where gguf-py can't write them, one malformed file or more per rule of formats.md §2.4, and `real_*.json` expectations of llama.cpp's vocabulary files (manifest entries; needs them in `fixtures/cache/`). Every file is read back with gguf-py's `GGUFReader` and `ggmllib.read_gguf` |
| `ggmllib.py` | Standard library only: the ggml type table (formats.md §2.2), a byte-level GGUF writer, `read_gguf` (a GGUF reader written from formats.md §2.1–§2.4 that reports the first violated rule's error kind and context), and the checks of both §3.12 schemas used by `tools/ci/check_fixtures.py` |
| `crosscheck_ggml.py` | The one-time cross-check of gguf-py against ggml's C `dequantize_row_*` (owner decision D4): not a CI step, see "C cross-check" below |
| `gen_llm_tiny.py` | The tiny LLM test models and their references (testing-strategy.md §3.13): a BPE tokenizer trained on public-domain text, three random-weight Llama-family models (`llama_mha`, `llama_gqa`, `mistral_swa`, release `fixtures-llm-tiny-v1`) and, from #152–#154, `qwen2_gqa`, `phi3_fused` and `gemma2_swa` (release `fixtures-llm-tiny-v2`; Qwen2's variant of the BPE tokenizer and two SentencePiece tokenizers trained with `sentencepiece`), as HF files and as GGUF through the pinned llama.cpp (F16, Q8_0, Q4_K_M, Q5_K_M, Q6_K) into `fixtures/cache/llm-tiny/` (`llm-tiny-*` manifest entries), and `fixtures/small/llm/`: PyTorch f64 references on each file (dequantized by gguf-py) and llama.cpp references (first-step logits, greedy tokens, top-1/top-2 gaps), and two Phi-3 configs with long-context RoPE. Needs llama.cpp at the reference commit, CMake and a C++ compiler, or `--check --torch-only` without them |
| `llamacpp_logits.cpp` | The llama.cpp side of `gen_llm_tiny.py` and `gen_llama3_8b_ref.py`: raw logits and greedy tokens through `llama.h` (built by the generator against the static libraries); an optional last argument sets the context size (`gen_llama3_8b_ref.py`: 512) |
| `gen_llama3_8b_ref.py` | The M3 exit reference (testing-strategy.md §3.16, #151): Llama-3-8B-Instruct Q4_K_M (manifest entry `tokenizer-llama3-model.gguf`) in llama.cpp on 12 candidate prompts, an f64 PyTorch reference of the same file one layer at a time, the gap threshold measured from them, and the 3 prompts it selects, into `fixtures/small/llama3_8b/`. Needs llama.cpp at the reference commit (as `gen_llm_tiny.py`), the model (4.9 GB) and about 8 GB of RAM |
| `gen_llama32_ref.py` | The Llama-3.2-1B reference of owner decision D2 into `fixtures/small/llama32_1b/` (§3.13): transformers in f64 and f32 on a downloaded `meta-llama/Llama-3.2-1B` directory (gated, never hosted) |
| `gen_tokenizer.py` | Tokenizer and chat-template fixtures in `fixtures/small/tokenizer/` (testing-strategy.md §3.14): a documented corpus with llama.cpp's tokenizer test inputs; for Llama 3, Mistral v0.3, Qwen2.5, Gemma 2, Phi-3 and the tiny tokenizer the ids of Python `tokenizers` (`tokenizer.json`) and of llama.cpp at the reference commit (GGUF, where the family has a GGUF source), with and without `add_special`, and the decoded texts (transformers' for `hf`, llama.cpp's pieces token by token for `gguf`); a long case (`long_whitespace`, 1,000,000 spaces then `x yz`: the text as a construction, the ids run-length encoded) checked against the pieces of pipelines.md §2.3.9; rendered chat templates (HF and GGUF) and prompt tokens in both content modes of pipelines.md §2.2.1; the definitions' fallback templates (taken from pipelines.md §2.4) against the model templates they stand in for (`fallbacks.json`). Writes the `tokenizer-*` manifest entries and the vocabulary-only GGUF files of the release `fixtures-tokenizer-v1`. Needs llama.cpp, a C++ compiler, network access (Hugging Face) and, for the gated Llama 3 and Gemma 2 files, `HF_TOKEN` |
| `llamacpp_tokenize.cpp` | The llama.cpp side of `gen_tokenizer.py`: `llama_tokenize` with per-call `add_special`/`parse_special`, `llama_detokenize` and `llama_token_to_piece`, and the vocabulary's special tokens and attributes, on a vocabulary-only load (built by the generator against the static libraries) |
| `gen_sampler.py` | Sampler fixtures in `fixtures/small/sampler/` (testing-strategy.md §3.15): a Python reference of pipelines.md §2.5 in `f64` with the draw from `polyrng.py`; per case the logits (`F32`, safetensors) and the session's tokens, per run the parameters, seed and step and the chosen id or `Internal`; `validation.json` for the request validation of the sampler fields. Standard library only, so CI runs its `--check` |
| `crosscheck_sampler.py`, `llamacpp_sampler.cpp` | The one-time cross-check of the sampler reference against llama.cpp's samplers at the reference commit (surviving candidates and their probabilities; the draws differ by design). Not a CI step |
| `fetch_fixtures.py` | Downloads `fixtures/manifest.json` entries into `fixtures/cache/` (size limit, SHA-256); names may be patterns (`'llm-tiny-*'`) |
| `fixturelib.py` | Shared, standard library only: sidecar format, safetensors header check, `--check` comparison, size budget |
| `test_*.py` | Unit tests; the ones that need PyTorch skip without it |

## Regenerate and check

```bash
python tools/reference/gen_ops.py            # rewrites fixtures/small/ops/ (removes cases that no longer exist)
python tools/reference/gen_ops.py --check    # regenerates into a temp dir, fails on changed/missing/extra files
python tools/reference/gen_grads.py          # rewrites fixtures/small/grads/
python tools/reference/gen_grads.py --check
python tools/reference/gen_models.py         # rewrites fixtures/small/models/
python tools/reference/gen_models.py --check
python tools/reference/gen_models.py --report  # the measured errors behind the model tolerances
python tools/reference/gen_training.py       # rewrites fixtures/small/init/ and fixtures/small/training/
python tools/reference/gen_training.py --check
python tools/reference/gen_training.py --report  # PyTorch f32's errors against the training references
python tools/reference/gen_train.py          # rewrites fixtures/small/train/
python tools/reference/gen_train.py --check
python tools/reference/gen_train.py --report # §3.1's op sequence, §3.3's formulas and PyTorch f32 against the references
python tools/reference/convert_mnist.py      # MNIST into fixtures/cache/mnist/ (prints SHA-256 and sizes)
python tools/reference/convert_mnist.py --check  # converts into a temp dir, compares with fixtures/manifest.json
python tools/reference/gen_mnist.py          # rewrites fixtures/small/mnist/ (needs fixtures/cache/mnist/)
python tools/reference/gen_mnist.py --check
python tools/reference/gen_mnist.py --report # PyTorch f32 against the f64 reference losses
python tools/reference/gen_quant.py          # rewrites fixtures/small/quant/
python tools/reference/gen_quant.py --check
python tools/reference/fetch_fixtures.py ggml-vocab-llama-bpe ggml-vocab-llama-spm ggml-vocab-aquila ggml-vocab-gemma-4
python tools/reference/gen_gguf.py           # rewrites fixtures/small/gguf/ (needs the four vocabulary files above)
python tools/reference/gen_gguf.py --check
python tools/reference/fetch_fixtures.py nltk-gutenberg                     # the tokenizer's training text
python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp            # rewrites fixtures/small/llm/ and fixtures/cache/llm-tiny/, updates the manifest
python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --check
python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --report   # llama.cpp vs PyTorch, f32 vs f64: the evidence of §3.13
python tools/reference/fetch_fixtures.py 'llm-tiny-*'
python tools/reference/gen_llm_tiny.py --check --torch-only                # without llama.cpp
python tools/reference/gen_llama32_ref.py --model <Llama-3.2-1B dir>       # writes fixtures/small/llama32_1b/
python tools/reference/fetch_fixtures.py tokenizer-llama3-model.gguf tokenizer-llama3-tokenizer.json
python tools/reference/gen_llama3_8b_ref.py --llama-cpp ../llama.cpp       # writes fixtures/small/llama3_8b/ (about 10 minutes)
python tools/reference/gen_llama3_8b_ref.py --llama-cpp ../llama.cpp --check
python tools/reference/gen_sampler.py         # rewrites fixtures/small/sampler/
python tools/reference/gen_sampler.py --check # what CI runs
python tools/reference/crosscheck_sampler.py --llama-cpp ../llama.cpp   # llama.cpp cross-check (local)
python tools/reference/fetch_fixtures.py ggml-vocab-llama-bpe ggml-vocab-llama-spm ggml-vocab-qwen2 ggml-vocab-phi-3 'llm-tiny-llama_mha-*'
python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp           # rewrites fixtures/small/tokenizer/, updates the tokenizer-* entries
python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp --check
python tools/reference/gen_tokenizer.py --llama-cpp ../llama.cpp --check --report   # HF vs llama.cpp, transformers vs tokenizers
python -m unittest discover -s tools/reference -v
python tools/ci/check_fixtures.py            # size budget and sidecar schema, what CI runs
```

Commit the regenerated files together with the generator change. Never edit a fixture by hand.

## Add an op case

1. Add a `Case` to `build_cases()` in `gen_ops.py`, usually through a helper:
   - Elementwise, comparison and logic ops: an `OpSpec` (op name, input names, PyTorch call) and
     `ew_case(spec, name, seed, dtype, description, shapes=..., values=...)`. The family helpers
     (`binary_arith_cases`, `unary_float_cases`, `minmax_cases`, `compare_cases`, …) build the
     standard case lists.
   - `matmul_case`, `reshape_case`, `cast_case` for those ops, or a new helper for a new op.
   - Reductions, `cumsum`, softmax and `top_k`: `reduce_case`, `arg_case`, `cumsum_case`,
     `softmax_case`, `topk_case` (`reduction_cases()`). They take `values=` or `make=` (`ties`,
     `positive`, `below_one`) and honor the layout prefixes below. A `matmul_case` name with a
     layout prefix feeds `a` as that view.
   - Shape, indexing and creation ops: `exact_case`, or `x_case` for one input `x`. A case name
     starting with `permuted_`, `transposed_`, `expanded_` or `strided_` builds its first input as
     that PyTorch view (`layout_input`), and the Rust harness feeds the same kind of view on the
     device (`feed_layout` in `crates/polypous-backend/tests/reference/common.rs`).
   - `nn` ops: `act_case`, `linear_case`, `embedding_case`, `conv_case`, `pool_case`, `norm_case`
     (`nn_cases()`), all built on `nn_case`. **Params** (graph-ir.md §2.4) are built after the
     inputs and listed in `Case.params` (the present ones, in catalog order; `()` if an op's
     optional params are all left out, `None` for ops without params). `write_case` puts them in
     the sidecar's `params` key (testing-strategy.md §3.2). Name a case without an optional param
     after it (`no_bias_f32`).
   - `op`: the IR op name (`core.add`), `name`: unique per op, ending in the dtype (`broadcast_row_f32`).
   - `seed`: a new fixed number, not shared with another case.
   - `inputs`: builds the inputs in the op's input order, **named like the op's inputs** in
     graph-ir.md §3 (`a`, `b`, `x`, `cond`, `index`, `xs0`… for `concat`; the output is `out`,
     `out0`… for `split`, `values` and `indices` for `top_k`), from the seeded NumPy generator
     (`uniform`, `integers`, `from_list`). Pick values the reference defines: no NaN or
     out-of-range values where PyTorch's result is undefined, and say so in `notes`.
   - `reference`: the PyTorch computation, in the dtype under test. If its bytes depend on the CPU
     (reductions, matmul, transcendentals), compute in f64 and round once (`ref_matmul`,
     `OpSpec(f64=True)`), and set `native` so the generator checks PyTorch's own result in the
     dtype against the tolerance.
   - `attributes`: the op's attributes, named as in the op catalog and written as a graph writes
     them (negative axes, `-1`, `"nan"`/`"inf"` strings; defaults may be left out).
   - `tolerance`: the defaults from testing-strategy.md §2 (`elementwise_tol`, `matmul_tol`,
     `reduction_tol`, `EXACT`).
     A looser tolerance needs a comment here and an explanation in the PR.
2. Run the generator, then `--check` twice, the unit tests and `tools/ci/check_fixtures.py`.
3. Add the op to a Rust reference test (`crates/polypous-backend/tests/reference_*.rs`), which
   loads every case of the op directory.
4. Keep fixtures small: each case under 1 MiB, `fixtures/small/` under 50 MiB. A few KB per case is enough.

## Add a gradient case

Layout, sidecar (schema version 2) and tolerances: [testing-strategy.md §3.6 and §2](../../docs/testing-strategy.md#36-gradient-fixtures-op-sidecar-schema-version-2);
conventions: [graph-ir.md §3.1.11](../../docs/specs/graph-ir.md#3111-gradients).

1. Add a `GradCase` to the op's family function in `gen_grads.py` (`elementwise_cases`, `shape_cases`,
   `reduction_cases`, `layer_cases`, `pool_cases`, `norm_cases`, `activation_cases`), usually through
   `case`, `unary`, `x_case` or a family helper:
   - `tensors`: the op's inputs in order, then its present params in catalog order (`params=`), then
     `mask` for `nn.dropout` in training mode, each from a builder (`rnd`, `signed`, `vals`, `choice`,
     `ints`, `bools`, `view`, `copy_of`, `keep_mask`). All floats are f32. Names as in graph-ir.md §3.
   - `fn`: the forward call on a dict of the tensors, returning one tensor (port `out`) or a dict by
     port; `call`: its PyTorch text. The generator derives the upstream gradients (one per float port,
     `upstream_values` unless `upstream=` gives them), the differentiable tensors (every float input,
     every param but `batch_norm`'s running statistics) and the `reference` string.
   - `seed`: a new fixed number, not shared with another case (the generator refuses duplicates).
   - Tie, kink and special-value cases use exactly representable values and set `spec=` to graph-ir.md
     §3.1.11's formula (`spec_maximum`, `spec_clamp`, …); the generator stops if PyTorch disagrees.
   - No NaN or ±inf in inputs or upstream gradients (unspecified there; the generator refuses them).
   - `mode="training"` only for `nn.batch_norm` and `nn.dropout`.
   - Tolerances: `op_tolerance(op)` for outputs and `GRADIENT` for gradients (§2); a stricter one
     needs a note, a looser one an explanation in the PR.
2. Run the generator, then `--check`, the unit tests and `tools/ci/check_fixtures.py`.

## Add a model or a model case

Layout, sidecar and tolerances: [testing-strategy.md §3.5 and §2](../../docs/testing-strategy.md#35-model-fixtures-schema-version-1).

1. A model is a `ModelSpec` in `MODELS` of `gen_models.py`: an `nn.Sequential` of named layers
   (`layers`), the input's name and shape without the batch dim, and fixed seeds for the weights
   and for calibration data (BatchNorm statistics). `layer_node` exports each layer as one graph
   node (node id = layer name, params named like the `state_dict` keys); a layer type it doesn't
   know is an error, so add its export there first (the op must exist in graph-ir.md §3).
   `extra_outputs` adds outputs computed from the last layer (the MLP's `log_softmax`).
2. A case is a `CaseSpec` in `CASES` (model, `batch<N>_<dtype>`, batch size, compute dtype, a new
   seed). The tolerance comes from the dtype (`TOLERANCES`, testing-strategy.md §2); the generator
   refuses to write a case where PyTorch's own result in the dtype or the runtime emulation misses it.
   Check the margins with `--report`.
3. Run the generator, `--check`, the unit tests and `tools/ci/check_fixtures.py`, then
   `cargo test -p polypous --test models`, which loads every case of every model directory listed
   in `MODELS` there.

## Large fixtures

Add an entry to `fixtures/manifest.json` (`name`, `url`, `sha256`, `size`, `license`, `path`;
testing-strategy.md §3.4), then `python tools/reference/fetch_fixtures.py NAME`.

## Quantized blocks and GGUF files

Layout, schemas and cases: [testing-strategy.md §3.12](../../docs/testing-strategy.md#312-quantized-blocks-and-gguf-files-m3).

- **Seeds.** Each case's seed is derived from its path (`ggmllib.case_seed("qmatvec", "q4_k_cancel_f32")`:
  the first 4 bytes of its SHA-256), so a new case gets its own seed without a registry. The GGUF
  files' data bytes come from SHA-256 in counter mode (`gen_gguf.det_bytes`), so the malformed and the
  byte-written files can be rebuilt and tested with the standard library (`test_gen_gguf.py` compares
  them with the committed files in CI).
- **`--check` and gguf-py's writer.** `GGUFWriter`'s output is deterministic (no timestamps, no
  host-dependent bytes), so `--check` compares bytes like the other generators.
- **Add a quant case:** a `QCase` in `dequantize_cases()`, or a `MatSpec` in `QMATVEC`/`QMATMUL`, or
  an entry of `QGET_ROWS`. Names start with the ggml type in lower case. Keep each case under 1 MiB.
- **Add a GGUF case:** a `ValidCase` in `valid_cases()` (`writer="gguf"` when `GGUFWriter` can write
  it) or an `ErrorCase` in `error_cases()` named `err_<rule>` with the error kind and context
  `ggmllib.read_gguf` must report. A new rule in formats.md §2.4 needs a change of `read_gguf` first.

## C cross-check

Owner decision D4: gguf-py's dequantization is checked once against ggml's C code from the pinned
llama.cpp (commit `75bfc7d`, the reference commit of formats.md §2), on the block bytes of every
committed quant fixture (all four kernels, all 23 types). Not a CI step. Commands, from the
repository root, with the pinned Python environment active and a C compiler (gcc 13 on Ubuntu 24.04
here); llama.cpp is fetched outside the checkout:

```bash
mkdir -p ../llama.cpp && cd ../llama.cpp && git init -q
git remote add origin https://github.com/ggml-org/llama.cpp
git fetch -q --depth 1 origin 75bfc7de2e3ef91254aae7dac51a382465b66e76 && git checkout -q FETCH_HEAD
cd - && python tools/reference/crosscheck_ggml.py --llama-cpp ../llama.cpp
```

The script builds `ggml/src/ggml-quants.c` as a shared library twice, with `-O2` and with
`-O2 -march=native -ffp-contract=fast` (contraction of `d * q - m` into FMAs), calls
`dequantize_row_<type>` through ctypes and compares bit for bit (any NaN matching any NaN) with
`gguf.quants.dequantize` and with the committed expected values.

**Result (2026-12-02, Python 3.14.6, NumPy 2.5.4, gguf 0.19.0, gcc 13.3, x86-64):** 0 mismatches in
both builds, 5,626,304 values over the 23 types (2,048 to 1,378,816 per type). NaN payloads differed
(counted, not failed: quantization.md §2.2 leaves them unspecified) for `IQ2_XXS` (500), `IQ2_XS`
(644), `IQ3_XXS` (378), `IQ3_S` (253) and `IQ2_S` (137) in both builds, and with contraction also for
`Q4_K` (88) and `Q5_K` (49). This agrees with quantization.md §2.5.

## Tiny LLMs and llama.cpp

Layout, rules and measurements: [testing-strategy.md §3.13](../../docs/testing-strategy.md#313-tiny-llm-test-models-schema-version-1-m3).
`gen_llm_tiny.py` needs a llama.cpp checkout at the reference commit (outside the repository); it
checks the commit, builds llama.cpp into `<llama.cpp>/build-polypous` (CPU only, the CMake flags of
`CMAKE_FLAGS`: AVX2/FMA, no native tuning, no AVX-512) and compiles `llamacpp_logits.cpp` against it:

```bash
mkdir -p ../llama.cpp && cd ../llama.cpp && git init -q
git remote add origin https://github.com/ggml-org/llama.cpp
git fetch -q --depth 1 origin 75bfc7de2e3ef91254aae7dac51a382465b66e76 && git checkout -q FETCH_HEAD
cd - && python tools/reference/fetch_fixtures.py nltk-gutenberg
python tools/reference/gen_llm_tiny.py --llama-cpp ../llama.cpp --check
```

- **Determinism.** Every hosted file (HF and GGUF) and every committed reference is reproducible byte
  for byte: seeded weights (one PCG64 stream per tensor), deterministic BPE training (and
  SentencePiece training in one thread for the v2 models), llama.cpp's
  converter and quantizer, and llama.cpp results that don't depend on the thread count (checked
  with 1, 3 and 4 threads), and the PyTorch configuration below. `--check` regenerates everything and compares the references byte for
  byte and the model files with the manifest's SHA-256.
- **llama.cpp outputs that depend on the C library.** ggml takes tanh from the C library, and
  `gemma2_swa`'s llama.cpp references differ between the cloud (glibc 2.39) and the Debian
  reference machine (glibc 2.41; the cause is likely, not verified). The llama.cpp cases of models
  whose llama.cpp graph evaluates tanh (`libm_dependent`) are written and compared only on
  `LLAMACPP_REFERENCE_LIBC`. Elsewhere a plain run leaves them as committed and `--check` reports
  them as not compared. Regenerate them on the reference machine (testing-strategy.md §3.13).
- **CPU-independent PyTorch numerics.** Run as programs, `gen_llm_tiny.py` and `gen_llama32_ref.py`
  set `ATEN_CPU_CAPABILITY=default`, `MKL_CBWR=COMPATIBLE` and 4 threads before importing PyTorch
  (`fixturelib.TORCH_CPU_ENV`), because their f64 results feed f16 and f32 roundings inside the
  computation; they refuse to run if the environment sets other values. Without it the references
  differed between AVX-512 and AVX2 machines. Importing them (the unit tests) changes nothing, so
  the other generators keep their numerics; tests that compare their bytes run them as programs.
- **The M3 exit reference.** `gen_llama3_8b_ref.py` uses the same llama.cpp build and the same
  PyTorch configuration ([testing-strategy.md §3.16](../../docs/testing-strategy.md)). Its f64 loop
  is proven by `test_gen_llama3_8b_ref.py` on the tiny models' GGUF files (bit for bit against their
  PyTorch cases; needs `fetch_fixtures.py 'llm-tiny-*'`). It compares llama.cpp's tokenization with
  the gated `tokenizer-llama3-tokenizer.json`; `--skip-hf-tokenizer` runs without that comparison
  (the output doesn't change).
- **Releases.** Each model's files live on its spec's release (`ModelSpec.release`): the v1 models
  on `fixtures-llm-tiny-v1`, `qwen2_gqa`, `phi3_fused` and `gemma2_swa` on `fixtures-llm-tiny-v2`
  (#152–#154 step 1; GitHub refuses releases from cloud sessions, so the owner's Debian
  reproduction creates it from its `--check --stage DIR` output). After a regeneration, upload every
  file of `fixtures/cache/llm-tiny/<model>/` to its release under the last part of its manifest
  `url`: the GGUF files under their own names (`llama_gqa-q4_k_m.gguf`), the HF files with the model
  as a prefix (`llama_gqa-config.json`, `gemma2_swa-tokenizer.model`). `--check --stage DIR` writes
  all 56 files, named so, into `DIR` once everything matches (27 for v1, 29 for v2). The generator
  rewrites the `llm-tiny-*` manifest entries in place: v1's first, unchanged, then v2's.
- **The converter and our tokenizers.** llama.cpp's converter refuses a BPE vocabulary it doesn't
  know. `convert_bootstrap` wraps its `get_vocab_base_pre` so that a tokenizer whose pre-tokenizer
  is exactly Llama 3's is written as `llama-bpe`, and Qwen2's tokenizer (the same vocabulary with
  Qwen2's pre-tokenizer) as `qwen2`; the generator checks that llama.cpp then tokenizes every prompt
  to the HF ids. The SentencePiece models (Gemma 2, Phi-3) go through the converter unchanged, from
  their `tokenizer.model`; their `tokenizer.json` is built by the generator in the form of the
  family's own file and checked against SentencePiece on every line of the training text. The
  converter imports `sentencepiece` (pinned) even for BPE vocabularies.
- **Changing a model, a prompt or a rule** changes the hosted files or the references: regenerate,
  commit `fixtures/small/llm/` and the manifest, and upload the new files under a new release name
  (`fixtures-llm-tiny-v3` for the changed models), so that the old manifest keeps working.

## Tokenizers and chat templates

Layout, sources, schema and how tests compare: [testing-strategy.md §3.14](../../docs/testing-strategy.md#314-tokenizer-and-chat-template-fixtures-schema-version-1-m3).
`gen_tokenizer.py` uses the llama.cpp checkout of the section above (the same commit and build
directory; it builds only the library and `llamacpp_tokenize.cpp`).

- **Inputs.** The HF files of each family are pinned in the generator (`FAMILIES`: the publisher's
  repository, revision, SHA-256, size); a missing one is downloaded and checked. Llama 3's and Gemma
  2's repositories are gated: set `HF_TOKEN` (an account that accepted the license) for the first
  run; the token is sent only to the Hub (never to a redirect target) and never written anywhere. The GGUF vocabularies are
  manifest entries: llama.cpp's `ggml-vocab-*` files, the tiny model's GGUF, and for the five M3
  families the metadata of a pinned GGUF model file (the publisher's for Qwen2.5 and Phi-3, a
  community conversion for the others), read by range requests (no model download).
- **Both content modes.** The opt-in ids are the references' whole-string results; the default's
  come from the fragment path of §3.14, which the generator proves on every case by reproducing the
  whole-string ids without placeholders.
- **Release.** The vocabulary-only GGUF files of Mistral v0.3, Qwen2.5 and Phi-3 live on the release
  `fixtures-tokenizer-v1`: after a regeneration that changes them, `--check --stage DIR` writes the
  files under their asset names (`<family>-vocab.gguf`) for upload. A changed file needs a new
  release name (`RELEASE`), so that the old manifest keeps working.
- **Fallback templates.** The generator reads each definition's fallback from pipelines.md §2.4 (its
  table row and the Jinja block it names), renders it with transformers and stops unless it equals
  the model template's render on every case of `FALLBACK_CONVERSATIONS`. A changed fallback in the
  spec needs the generator run and the test-data copy
  `crates/polypous-pipelines/tests/data/chat_fallbacks.json` updated by hand; `check_fixtures.py`
  fails until all three agree.
- **Add a case.** A corpus case: an entry in `polypous_corpus()` with its purpose; one too long for a
  line: an entry in `LONG_CASES` (a construction), and its pieces in `LONG_PIECES` if a split pattern
  of pipelines.md §2.3.8 must give them. A conversation, a marker or a position: `chat_cases()`,
  `MARKERS`, `POSITIONS`. A family: an entry in `FAMILIES` (HF files and the GGUF source); its chat
  files and, if its definition has a fallback, the definition in `fixturelib.FALLBACK_TEMPLATES`
  and `FALLBACK_CONVERSATIONS`.
  Then run the generator, `--check`, the unit tests and `tools/ci/check_fixtures.py`.

## Sampler

Layout, schema, cases and how tests compare: [testing-strategy.md §3.15](../../docs/testing-strategy.md#315-sampler-fixtures-schema-version-1-m3).

- **Exactness.** `gen_sampler.py` stops if a run's decision lies within `MARGIN` (1e-9, relative) of
  a boundary, unless the run is exact by design (weights 1 and 0, `min_p = 1`), so the platform's
  `exp`/`log` and the summation order can't change a committed id. A new case that trips it needs
  another seed or value.
- **Add a case:** a `Case` in `cases()` with its `Run`s (`params()` for the defaults with changes,
  `only()` for every step off except the given ones; `seeded()` for a grid of seeds and steps). Then
  run the generator, `--check`, the unit tests and `tools/ci/check_fixtures.py`.
