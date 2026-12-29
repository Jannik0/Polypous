# Official `.polyp` architecture definitions

This directory holds the architecture-family definitions shipped with Polypous. They are compiled
into `polypous-polyp` (`polypous_polyp::builtins::BUILTINS`), validated when an `Engine` is
created, and are also valid standalone files (`polyp validate polyps/llama.polyp`). Format:
[docs/specs/polyp-format.md](../docs/specs/polyp-format.md); how the M3 families are written:
§9.6 there.

| File | Id | Families | Matches | Milestone |
|---|---|---|---|---|
| `llama.polyp` | `polypous.llama` | Llama 2, 3, 3.1 and 3.2; also Mistral GGUF files, which the converter writes as `llama` (loaded as full attention, as llama.cpp does) | GGUF `general.architecture` `llama`, HF `model_type` `llama` | M3 (#150) |
| `mistral.polyp` | `polypous.mistral` | Mistral (HF, with its sliding window; GGUF when chosen explicitly, full attention) | HF `model_type` `mistral` | M3 (#150) |
| `gemma2.polyp` | `polypous.gemma2` | Gemma 2 (alternating sliding and full layers, both softcaps, the post-norms, `1 + w` norms; the GGUF attention scale by llama.cpp's rule) | GGUF `general.architecture` `gemma2`, HF `model_type` `gemma2` | M3 (#153) |
| `phi3.polyp` | `polypous.phi3` | Phi-3 without long-context RoPE (`longrope`/`su` models fail as `UnsupportedModel`); HF with its sliding window, GGUF as full attention | GGUF `general.architecture` `phi3`, HF `model_type` `phi3` | M3 (#154) |
| `qwen2.polyp` | `polypous.qwen2` | Qwen2 and Qwen2.5 (q/k/v biases, GQA, tied or separate output; full attention: a sliding window or RoPE scaling fails a check) | GGUF `general.architecture` `qwen2`, HF `model_type` `qwen2` | M3 (#152) |

Planned (see [roadmap](../docs/roadmap.md)):

| File | Families | Milestone |
|---|---|---|
| `whisper.polyp` | Whisper | M5 |
| `sd15.polyp` | Stable Diffusion 1.5 | M6 |
| `sdxl.polyp` | Stable Diffusion XL | M6 |

Rules:
- Every definition here must have a model reference test ([testing strategy](../docs/testing-strategy.md)):
  `llama.polyp` and `mistral.polyp` against the tiny LLM models of §3.13
  (`crates/polypous/tests/llm_tiny.rs`, `crates/polypous-polyp/tests/models.rs`), `qwen2.polyp`
  against `qwen2_gqa` (the same `llm_tiny*.rs`, `crates/polypous-polyp/tests/qwen2.rs`), `phi3.polyp`
  against `phi3_fused` (the same `llm_tiny*.rs`, `crates/polypous-polyp/tests/phi3.rs`), `gemma2.polyp`
  against `gemma2_swa` (the same `llm_tiny*.rs` and `models.rs`).
- A new file must be added to `BUILTINS` (`crates/polypous-polyp/src/builtins.rs`); a test checks
  that every file here is there and validates.
- Their tokenizer and chat-template components are checked against
  `crates/polypous-pipelines/tests/data/tokenizer_components.json` and `chat_fallbacks.json`
  (pipelines.md §2.3.6–§2.3.8, §2.4), so the lists the fixtures test can't drift.
- No model-specific code (ADR-0016): what a family needs is data here.
- Ids use the reserved `polypous.` prefix. `requires.polypous` is `>=0.0.0` until the first
  release. License: MIT.
