# Roadmap

Milestones are ordered by dependency. Each has **exit criteria**. A milestone is done when every
criterion is demonstrated by an automated test or a documented manual check on the reference
machine. Work items for each milestone are tracked as issues or task files; this document only
defines scope.

Legend: **[T1]** reference machine (CUDA + Vulkan), **[CI]** runs in hosted CI (CPU, plus software
Vulkan where possible).

---

## M0 — Foundations

**Status: done (2026-11-06).** Exit criteria verified on Windows 11 and Debian 13, results in
[#7](https://github.com/Jannik0/Polypous/issues/7#issuecomment-6684237754). M0 also delivered
crash-safe probing in a separate prober process with a probe cache ([ADR-0013](adr/0013-crash-safe-device-probing.md)).
Current state and known limitations: [status.md](status.md).

Scope: Cargo workspace, CI, Burn pin, backend selection, device discovery.

- Workspace with the crates from [architecture.md](architecture.md) (empty where not yet needed).
- Burn version pinned ([ADR-0007](adr/0007-burn-version-pinning.md)); `rust-toolchain.toml` pinned.
- `polypous-backend`: `BackendKind { Cuda, Metal, Vulkan, Cpu }`, compiled in via cargo features;
  device discovery that reports name, kind, dedicated memory, unified-memory flag; init failures are
  caught and reported, not fatal.
- `DynTensor` with dynamic rank (1–6) and dtype (f32, f16, bf16, i64, i32, bool).
- `polyp devices` CLI command.
- CI: fmt, clippy, tests on Linux + Windows (CPU), and Vulkan via a software driver (lavapipe) if feasible.

**Exit:** `polyp devices` on T1 lists the RTX 3060 (CUDA + Vulkan), the Intel iGPU (Vulkan) and the
CPU, with correct dedicated VRAM. A simple matmul gives matching results on all of them. Building
without CUDA installed still succeeds and falls back cleanly.

## M1 — Graph IR and interpreter

**Status: done (2026-11-18)**, with one known limitation: f32 `matmul` and `nn.linear` on CUDA miss f32
accuracy because Burn runs them on TF32 tensor cores ([#64](https://github.com/Jannik0/Polypous/issues/64)). Exit criteria
verified on Windows 11 and Debian 13, results in [#47](https://github.com/Jannik0/Polypous/issues/47#issuecomment-6990026543).

Scope: [Graph IR spec](specs/graph-ir.md) core opset; interpreter; safetensors.

- `polypous-ir`: types, JSON serde, validation, symbolic shape inference, `repeat` blocks.
- `polypous-backend`: implementations of the core opset.
- `polypous-runtime`: interpreter running on a single device.
- `polypous-formats`: safetensors reader (mmap, sharded).
- Graph + safetensors save/load.

**Exit:** reference tests for every core op pass on CPU **[CI]** and CUDA/Vulkan **[T1]**. An MLP and a
small CNN defined as JSON give the same outputs as identical PyTorch models with the same weights.

## M2 — Training toolkit

**Status: done (2026-11-30)**, with the same known limitation as M1: f32 `matmul` and `nn.linear`
on CUDA miss f32 accuracy (TF32 in Burn, [#64](https://github.com/Jannik0/Polypous/issues/64)), which
also shows in the f32 gradients, the training-mode graphs and the CUDA MNIST reference losses. Exit
criteria verified on Windows 11 and Debian 13, results in
[#85](https://github.com/Jannik0/Polypous/issues/85#issuecomment-7272143451).

Scope: [Training spec](specs/training.md).

- Params in a Polypous param store, gradients through Burn's autodiff on `DynTensor`, and own
  optimizers that follow PyTorch ([ADR-0014](adr/0014-training-on-dyntensor-with-own-optimizers.md));
  parameter init from IR specs with a Polypous host random generator; the training modes of
  `batch_norm` and `dropout`; gradients of every differentiable op.
- Declarative training config; SGD, Adam, AdamW; constant / step / cosine / warmup schedules;
  gradient clipping; MSE, cross-entropy, BCE losses; accuracy/loss metrics.
- Built-in datasets: in-memory tensors, safetensors, CSV, image folder (PNG), validation split.
- Events, cancellation, checkpoints, resume, export; `polyp train`.
- `f32` only: `f16`/`bf16` training is mixed-precision training, under "Later". Graph `functions`/`call`
  stay unsupported in M2 ([graph-ir.md §2.7](specs/graph-ir.md#27-subgraphs-functions)).

**Exit:** MNIST-sized CNN trains to the expected accuracy from a JSON graph + JSON config on CPU and
CUDA. Gradients of every differentiable op match PyTorch. Training resumes correctly from a checkpoint.

## M3 — Pretrained LLMs: GGUF, quantization, text generation

Scope: [Quantization spec](specs/quantization.md), [`.polyp` spec](specs/polyp-format.md),
[Pipelines spec](specs/pipelines.md) (text generation).

- GGUF reader (metadata, tensor infos, tokenizer data, chat template).
- `.polyp` parser, expression evaluator, weight-map resolver; `polyp validate` CLI.
- Quantized kernels: Q8_0, Q4_K, Q5_K, Q6_K (GPU via CubeCL, CPU via SIMD); dequantize-on-load
  fallback for every other GGUF type.
- Transformer opset additions: RoPE variants, grouped-query attention with KV cache, SwiGLU,
  sliding window. RMSNorm exists since M1 (`nn.rms_norm`); M3 checks it covers the M3 models.
- `polyps/llama.polyp` (Llama 2/3) and `polyps/mistral.polyp`, then Qwen2/2.5, Gemma 2, Phi-3. Each
  family is data only: the code stays model-agnostic ([ADR-0016](adr/0016-model-agnostic-inference.md)).
- Text-generation pipeline: tokenizer from GGUF/`tokenizer.json`, chat template (minijinja),
  samplers, streaming, stop conditions.
- Model runs on a **single device** in this milestone.

**Exit:** a Llama-3-8B Q4_K_M GGUF produces the same greedy tokens as llama.cpp for a fixed prompt
(first N tokens, within documented logit tolerance), on CPU **[CI-nightly]** and CUDA/Vulkan **[T1]**.
The same model loads from HF safetensors (BF16, the publisher's format): its weight map resolves and every shape and dtype
checks out (`polyp validate --weights`), without running it, because 8B in BF16 (about 16 GB) fits
neither the 6 GB GPU nor 16 GB of RAM on a single device. The HF path is run end to end on the tiny
test models and on Llama-3.2-1B (BF16) against transformers, on every device (owner decision D2, #129;
D2 says F16, but the publisher's files of both models are BF16, of the same size, #155).

## M4 — Tiered placement and streaming → **v1 target**

Scope: [Placement spec](specs/placement.md).

- Memory estimation per block; placement planner; pre-load `Estimate`.
- Mixed GPU + CPU execution with activation transfer at boundaries.
- Disk streaming: mmap, background prefetch, bounded staging buffers.
- Fallback on backend init failure and on out-of-memory (re-plan with smaller budget).
- `bf16` weights of `nn.linear`/`nn.embedding` kept as `bf16` on devices without `bf16` compute
  (Vulkan), read by `polypous-quant`'s kernels ([#176](https://github.com/Jannik0/Polypous/issues/176);
  owner decision on #173).

**Exit:** all v1 LLM scenarios from the [project brief](project-brief.md#6-v1-target) pass:
7B Q4_K_M interactive on T1 and on a CPU-only run; a 30B+ Q4 model runs on T1 using all three tiers
with correct output; the estimate is within ±25% of the measured peak memory.

## M5 — Speech recognition

- Audio decoding (WAV, plus MP3/FLAC/OGG via pure-Rust decoders), resampling, log-mel spectrogram.
- Whisper `.polyp` (encoder-decoder, cross-attention), timestamps, long-audio chunking, language detection.

**Exit:** Whisper base/small transcripts match the reference implementation (exact text under greedy decoding) on the fixture clips **[T1]**.

## M6 — Image generation

- Diffusion pipeline: CLIP text encoder, UNet, VAE decoder, schedulers (DDIM, Euler, Euler a, DPM++ 2M).
- SD 1.5 `.polyp`, then SDXL, then a DiT/flow model (for example Flux, if feasible on the reference hardware via quantization + streaming).

**Exit:** SD 1.5 at a fixed seed and scheduler gives an image whose latents match the diffusers reference within tolerance **[T1]**.

## M7 — Embedding interface

- `polypous-capi`: stable C ABI with handles, JSON configs, event callbacks, cancellation.
- Generated C header, ABI version, example C program.
- Guide: "Writing a language wrapper" (including a Node.js N-API sketch).

**Exit:** the C example loads a model, streams tokens and cancels generation. ABI checks run in CI.

## Later (unscheduled)

OpenAI-compatible HTTP server crate · quantizing models when loading · LoRA fine-tuning ·
mixed-precision training (f16/bf16 with f32 master weights and loss scaling) · more
architectures (MoE such as Mixtral/Qwen-MoE, multimodal) · splitting a model across multiple GPUs ·
ONNX import for the builder · speculative decoding.
