# ADR-0016: Model-agnostic inference

- **Status:** Accepted (2026-12-12)
- **Date:** 2026-12-12
- **Updated:** 2026-12-12, the known gaps are closed (PR 206, PR 208, PR 209, PR 210). 2026-12-20, the
  fallback templates compile and render since #149 (PR 225), and "Telling generic from model-specific"
  was added. 2026-12-20, the examples follow the generic names of #230. The decision is extended by
  the owner's "Naming" rule (2026-12-20) and is otherwise unchanged.
- **Deciders:** project owner (+ authoring agent)
- **Supersedes / Superseded by:** —

## Context

Polypous runs many model families with one code base: architecture families are data-only `.polyp`
files ([ADR-0006](0006-polyp-files-are-data-only.md)), and the model files (GGUF, safetensors with
`config.json` and the tokenizer files) carry the weights and most of the metadata. During #148 the
tokenizer spec still held per-model knowledge in code (llama.cpp's end-of-generation and
fill-in-the-middle name lists, the Phi-3 whitespace rule keyed on `general.name`). The owner moved
it into the `.polyp` (PR 202, PR 203) and made the principle a rule.

## Decision

**Polypous stays generic and model-agnostic. All model-specific information required for inference
comes from the model files themselves or from the model's `.polyp`.**

- **Generic (code):** algorithms and formats that are not tied to one model: file formats (GGUF,
  safetensors), quantization formats and kernels, the IR ops (including parameterized variants such
  as a RoPE scaling formula, selected and parameterized by the `.polyp`), tokenizer algorithms
  (byte-level BPE, SentencePiece-style BPE, the `tokenizers` crate), the chat-template engine, the
  sampler, the runtime and placement.
- **Model-specific (data):** everything that differs between models or families: architecture and
  hyperparameters, weight names and transforms, vocabularies and merges, special tokens and their
  roles, pre-tokenizer patterns, BOS/EOS defaults, chat templates, request defaults, and any rule
  that applies only to some models. It comes from the model files, or, where they lack it, from the
  family's `.polyp`.
- **No model detection in code:** code never branches on a model's name, architecture string or
  family (for example `general.name` or `general.architecture`) to change behavior. Selecting a
  `.polyp` by its `match` rules is data, not code.
- **Adding a model family** needs a `.polyp` (and, if it needs new computation, a generic op or
  algorithm), never a model-specific branch.
- **References keep their role:** where llama.cpp or transformers apply per-model heuristics, a
  family's `.polyp` carries the values that reproduce them, and the reference tests prove it.
- **Naming (owner decision, 2026-12-20):** code names algorithms generically. A model's name
  appears only for values read from model files or other formats, for reference implementations
  (llama.cpp, transformers), and for a family's own data and tests (its `.polyp`, fixtures from its
  files, tests of its values).

## Telling generic from model-specific (informative)

Generic code names an algorithm by what it computes, not by the model that made it known (the
"Naming" rule above). A model's name still reaches code as a value of a file or format, which the
code maps to the generic name; the `.polyp` or the model file selects the algorithm, and code never
picks it by detecting the model:

- The RoPE scaling variant `ntk_by_parts` of `transformer.rope` (graph-ir.md) is NTK-by-parts
  interpolation, selected and parameterized by a `.polyp`; any family may use it. transformers
  calls it `rope_type: "llama3"`, and a family's `.polyp` maps that `config.json` value to
  `ntk_by_parts` as data. Likewise the pairing style `rotate_half` (transformers' name for it).
- The GGUF tokenizer types (`tokenizer.ggml.model`) `gpt2` and `llama` are values of the file. The
  tokenizer reads them and works internally with the algorithms they select, byte-level BPE and
  SentencePiece-style BPE; its messages name both ("a SentencePiece-style (`llama`) tokenizer
  needs …").
- `general.architecture` and `model_type` may appear in messages (the `no_matching_definition`
  error names them) and in a `.polyp`'s `match` rules, never in a branch that changes behavior.

What is never allowed: a table in code keyed by a model or family name (special tokens, templates,
regexes, defaults), a fallback that guesses a model's values when its files and `.polyp` lack them,
or a test that passes only because code knows the model. A reviewer checks a change against this
list; the audit of 2026-12-20 (after #149) found no violation.

## Consequences

- Specs and code that hold model-specific data are bugs against this ADR; they move to the `.polyp`
  (with the limits and codes of polyp-format.md) or to what the model files provide.
- `.polyp` files get richer, so their limits, validation and the data-only rule (ADR-0006, no code,
  bounded work) matter more. Data that a generic engine interprets (for example a regular
  expression) needs a bounded engine and size limits.
- Test fixtures that exercise per-family behavior take the family's values from its `.polyp` (or
  test data checked against it), as the tokenizer fixtures do since PR 203.

## Known gaps at acceptance

The audit of 2026-12-12 found three places that held model-specific data. All three moved to the `.polyp` (specs PR 206 and PR 208, fixtures PR 209, code PR 210); compiling and rendering fallback templates came with #149 (PR 225):

- **The GGUF pre-tokenizer table** (pipelines.md §2.3.1): `tokenizer.ggml.pre` names (`llama-bpe`,
  `llama3`, `llama-v3`, `qwen2`) map to built-in split regexes, `ignore_merges` and BOS defaults in
  `polypous-pipelines` and `polypous-polyp`.
- **BOS/EOS defaults** when a GGUF file has no `add_bos_token`/`add_eos_token` (by tokenizer type
  and pre-tokenizer).
- **The built-in chat templates** (pipelines.md §2.4: `llama3`, `chatml`, `mistral`, `gemma`,
  `phi3`), selected by name from a `.polyp`. Only the names are in code so far; the rendering is
  #149's.


