# Spec: `.polyp` Architecture Definitions

**Status:** Binding for M3: §1–§14. §15 lists what v1 leaves out. **Crate:** `polypous-polyp`
**Decisions:** [ADR-0006](../adr/0006-polyp-files-are-data-only.md) (`.polyp` files are data
only), [ADR-0008](../adr/0008-wrapper-friendly-api.md) (the API that loads them),
[ADR-0016](../adr/0016-model-agnostic-inference.md) (model-agnostic inference)

A `.polyp` file teaches Polypous an **architecture family** (for example "Llama-style decoder-only
transformers"). Together with a model source (a GGUF file or a Hugging Face directory, §6) it
becomes a runnable model. `.polyp` files are **data only**: they cannot contain or reference
executable code. Anything that needs code (tokenizers, samplers, chat-template rendering, audio
processing) is a **built-in pipeline component** that the file can only select and configure
([pipelines.md](pipelines.md)).

Polypous' code is **model-agnostic** (ADR-0016): whatever a family needs that its model files don't
provide (special-token roles, pre-tokenizer patterns, BOS/EOS defaults, fallback chat templates,
request defaults, per-family rules) belongs in its `.polyp`, never in code.

`polypous-polyp` is pure Rust with no Burn and no GPU dependency ([architecture.md §2](../architecture.md#2-crates)).
It parses and validates definitions, evaluates expressions, matches definitions to model sources,
instantiates graph templates into plain graphs ([graph-ir.md](graph-ir.md)) and resolves weight
maps for the runtime ([runtime.md §2](runtime.md#2-weights)). It reads model metadata through
`polypous-formats` ([formats.md](formats.md)) and never uploads anything.

## 1. Overview

| Section | Purpose | § |
|---|---|---|
| Header | Identity, version, license, required Polypous and opset versions | §4 |
| `match` | Which model sources the definition applies to | §7 |
| `hyperparameters` | Named, typed values read from model metadata or computed by expressions | §8 |
| `checks` | Conditions a model must meet, with a message for the user | §8.5 |
| `graphs` | Graph templates: Graph IR with expressions, conditional nodes and expanded params | §9 |
| `weights` | How tensors of the model source map to graph params, per source, with transforms | §10 |
| `pipeline` | The task, its built-in components and its defaults | §11 |

A `.polyp` does **not** contain weights, vocabularies or other large assets. Those come from the
model source. Loading a model with a definition runs the steps of §12 in a fixed order.

## 2. Example (informative, abbreviated)

```json
{
  "format": "polypous.polyp",
  "format_version": 1,
  "id": "polypous.llama",
  "version": "1.0.0",
  "name": "Llama-style decoder-only transformer",
  "description": "Llama 2 and 3 and compatible models (also Mistral GGUF files, written as `llama`).",
  "license": "MIT",
  "requires": { "polypous": "^0.1.0", "opsets": { "core": 1, "nn": 1, "transformer": 1 } },

  "match": [
    { "source": "gguf", "metadata": { "general.architecture": ["llama"] } },
    { "source": "hf", "config": { "model_type": ["llama"] } }
  ],

  "hyperparameters": {
    "arch":       { "type": "string", "from": { "gguf": "general.architecture" }, "default": "llama" },
    "n_layers":   { "type": "int",    "from": { "gguf": "${arch}.block_count", "hf": "num_hidden_layers" } },
    "hidden":     { "type": "int",    "from": { "gguf": "${arch}.embedding_length", "hf": "hidden_size" } },
    "ffn":        { "type": "int",    "from": { "gguf": "${arch}.feed_forward_length", "hf": "intermediate_size" } },
    "n_heads":    { "type": "int",    "from": { "gguf": "${arch}.attention.head_count", "hf": "num_attention_heads" } },
    "n_kv_heads": { "type": "int",    "from": { "gguf": "${arch}.attention.head_count_kv", "hf": "num_key_value_heads" }, "default": "${n_heads}" },
    "head_dim":   { "type": "int",    "from": { "gguf": "${arch}.attention.key_length", "hf": "head_dim" }, "default": "${hidden // n_heads}" },
    "rms_eps":    { "type": "float",  "from": { "gguf": "${arch}.attention.layer_norm_rms_epsilon", "hf": "rms_norm_eps" } },
    "rope_theta": { "type": "float",  "from": { "gguf": "${arch}.rope.freq_base", "hf": ["rope_parameters.rope_theta", "rope_theta"] }, "default": 10000.0 },
    "rope_style": { "type": "string", "expr": "source() == 'gguf' ? 'interleaved' : 'rotate_half'" },
    "vocab":      { "type": "int",    "expr": "tensor_dim(source() == 'gguf' ? 'token_embd.weight' : 'model.embed_tokens.weight', 0)" },
    "max_ctx":    { "type": "int",    "from": { "gguf": "${arch}.context_length", "hf": "max_position_embeddings" } },
    "tied":       { "type": "bool",   "expr": "!has_tensor('output.weight') && !has_tensor('lm_head.weight')" }
  },

  "checks": [
    { "expr": "n_heads % n_kv_heads == 0", "message": "${n_heads} query heads can't share ${n_kv_heads} key/value heads." }
  ],

  "graphs": {
    "decoder": {
      "format": "polypous.graph", "format_version": 1,
      "opsets": { "core": 1, "nn": 1, "transformer": 1 },
      "dims": { "batch": { "max": 1 }, "seq": {}, "ctx": {} },
      "inputs": [
        { "name": "tokens", "dtype": "${@load.index_dtype}", "shape": ["batch", "seq"] },
        { "name": "past",   "dtype": "${@load.index_dtype}", "shape": [1] }
      ],
      "outputs": [ { "name": "logits", "value": "head" } ],
      "params": [
        { "name": "embed.weight", "dtype": "float", "shape": ["${vocab}", "${hidden}"] },
        { "name": "layers.{i}.attn_q.weight", "dtype": "float", "shape": ["${n_heads * head_dim}", "${hidden}"], "expand": "${n_layers}" },
        { "name": "head.weight", "dtype": "float", "shape": ["${vocab}", "${hidden}"], "when": "!tied" }
      ],
      "nodes": [
        { "id": "embed", "op": "nn.embedding", "inputs": { "ids": "tokens" }, "params": { "weight": "embed.weight" } },
        { "id": "layers", "op": "repeat", "count": "${n_layers}", "carry": { "h": "embed" },
          "body": { "params_prefix": "layers.{i}.", "state_prefix": "layers.{i}.", "...": "attention + SwiGLU block" } },
        { "id": "last", "op": "core.slice", "inputs": { "x": "layers:h" }, "attrs": { "dim": 1, "start": -1 } },
        { "id": "norm", "op": "nn.rms_norm", "inputs": { "x": "last" }, "params": { "weight": "norm.weight" }, "attrs": { "eps": "${rms_eps}" } },
        { "id": "head", "op": "nn.linear", "inputs": { "x": "norm" },
          "params": { "weight": "${tied ? 'embed.weight' : 'head.weight'}" } }
      ]
    }
  },

  "weights": {
    "decoder": {
      "rules": [
        { "param": "embed.weight", "gguf": "token_embd.weight", "hf": "model.embed_tokens.weight" },
        { "param": "layers.{i}.attn_q.weight", "gguf": "blk.{i}.attn_q.weight", "hf": "model.layers.{i}.self_attn.q_proj.weight" },
        { "param": "head.weight", "gguf": "output.weight", "hf": "lm_head.weight", "when": "!tied" }
      ],
      "ignore": { "hf": ["model.layers.*.self_attn.rotary_emb.inv_freq"] }
    }
  },

  "pipeline": {
    "task": "text-generation",
    "graph": "decoder",
    "io": { "tokens": "tokens", "past": "past", "logits": "logits" },
    "context": { "dim": "ctx", "limit": "${max_ctx}", "default": "${min(max_ctx, 4096)}" },
    "components": {
      "tokenizer":     { "kind": "auto", "eog_tokens": ["<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<|end|>",
                         "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "</s>", "<eos>"] },
      "chat_template": { "kind": "from_model", "fallback": { "template": "{{ bos_token }}{% for m in messages %}{{ '<|start_header_id|>' + m['role'] + '<|end_header_id|>\\n\\n' + m['content'] | trim + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}" } },
      "sampler":       { "kind": "standard" }
    },
    "defaults": { "temperature": 0.8, "top_p": 0.95 }
  }
}
```

## 3. The file

### 3.1 Encoding and JSON rules

- UTF-8 JSON (RFC 8259), extension `.polyp`. A byte order mark, bytes that are not UTF-8, a
  trailing value after the root, and **duplicate object keys** anywhere (also inside graph
  templates and `meta`) are `invalid_json`. The root is an object.
- **No comments and no trailing commas** (JSONC is not accepted, §15). Fields named `_comment`
  (any JSON type) may appear in every object of the document. They are removed before anything
  else is checked, except inside `meta` values, which are kept verbatim. They are counted for the
  limits of §3.3.
- `meta` (any JSON value) may appear on the root; it is opaque and never interpreted. Graph
  templates keep the Graph IR's own `meta` fields (graph-ir.md §2.8).
- **Unknown fields are errors** (`unknown_field`) in every object this spec defines, except
  `_comment` and inside `meta`. Inside a graph template the Graph IR's field rules apply after
  instantiation (graph-ir.md §2.9), plus the template fields of §9.
- Numbers: JSON integers (no fraction, no exponent) are integers and must fit in `i64`; any other
  number is a float and must be finite. A float where an integer is expected is `invalid_value`.

### 3.2 Root fields

| Field | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `format` | string | yes | — | Exactly `"polypous.polyp"` (`unsupported_format` otherwise) |
| `format_version` | integer | yes | — | `1` (`unsupported_format` otherwise). `format` and `format_version` are checked first; if either is missing or unsupported, nothing else is checked |
| `id` | string | yes | — | §4.1 |
| `version` | string | yes | — | Semantic version of the definition, §4.2 |
| `name` | string | yes | — | Human-readable name, 1–128 bytes |
| `description` | string | no | `""` | ≤ 4,096 bytes |
| `license` | string | no | null | SPDX license expression of the definition file itself, 1–256 bytes (not of the models it loads) |
| `authors` | array of strings | no | `[]` | ≤ 32 entries, each 1–256 bytes |
| `homepage` | string | no | null | An `https://` or `http://` URL, ≤ 1,024 bytes. Never fetched |
| `requires` | object | yes | — | §4.3 |
| `match` | array | yes | — | §7.1, 1–64 alternatives |
| `hyperparameters` | object | no | `{}` | §8 |
| `checks` | array | no | `[]` | §8.5 |
| `graphs` | object | yes | — | §9, 1–16 graph templates |
| `weights` | object | yes | — | §10, one entry per graph that declares params |
| `pipeline` | object | yes | — | §11 |
| `meta` | any | no | — | Opaque |

Strings in header fields (`id` … `homepage`) and in `match` are plain strings: `${` has no
meaning there. Template strings (§5.1) appear only where this spec says so.

### 3.3 Limits

Definition files are untrusted (§14). Every limit is checked before the memory it protects is
allocated: the file size from the file's metadata before reading (and the read is capped), the
JSON value count by a pre-pass over the bytes before the tree is built, counts from a model's
metadata before arrays are materialized, and the size of an instantiated graph from the expand
counts before expanding (§9.4).

| Limit | Value | Code |
|---|---|---|
| File size | ≤ 16 MiB | `document_too_large` |
| JSON values (scalars, arrays and objects; object keys don't count) | ≤ 1,000,000 | `document_too_large` |
| JSON nesting depth | ≤ 128 | `json_too_deep` |
| Any JSON string (also object keys) | ≤ 256 KiB; expression and template strings ≤ 4,096 bytes; chat templates (§11.2) ≤ 256 KiB; token texts of the tokenizer component (§11.2) ≤ 4,096 bytes | `string_too_long` |
| `match` alternatives; conditions per alternative | ≤ 64; ≤ 64 | `too_many_items` |
| Hyperparameters | ≤ 256 | `too_many_items` |
| `checks` | ≤ 64 | `too_many_items` |
| Graphs | 1–16 | `too_many_items` |
| Template params (before expanding); `expand` count | ≤ 4,096; 0–65,536 | `too_many_items`, `invalid_expand` |
| Params of one graph after expanding | ≤ 1,048,576 | `too_many_items` |
| Weight rules per graph; transforms per rule; `ignore` patterns per source | ≤ 4,096; ≤ 16; ≤ 256 | `too_many_items` |
| Expressions | ≤ 4,096 bytes, syntax depth ≤ 64 (§5.2) | `expression_too_complex` |
| String values produced by expressions | ≤ 65,536 bytes | `evaluation_error` |
| Array hyperparameters (`int[]`, `float[]`, `string[]`) | ≤ 65,536 elements, checked from the array's header (GGUF) or length (`config.json`) before any element is read; a `string[]` also each element ≤ 65,536 bytes and ≤ 1 MiB of string bytes per array, checked element by element while reading | `metadata_type` (a literal `default` past them, §8.1: `invalid_hyperparameter`) |
| Pipeline components | ≤ 16 | `too_many_items` |
| Token texts per list of the tokenizer component (`eog_tokens`, each `fim_tokens` group, `strip_after_special.except`; §11.2) | ≤ 64 | `too_many_items` |
| `pre_tokenizers` entries of the tokenizer component (§11.2); their keys; their patterns | ≤ 64; 1–256 bytes; 1–4,096 bytes, compiled within pipelines.md §2.3.9's limits (NFA ≤ 1 MiB each, nesting ≤ 64) | `too_many_items`; `string_too_long`; `string_too_long`, `invalid_component` |
| An instantiated graph | the limits of graph-ir.md §4.3 | the Graph IR's codes (§9.4) |

`too_many_items` reports the pointer of the list or object.

### 3.4 Diagnostics and error codes

Validation collects every error it can, like the Graph IR (graph-ir.md §4): an error that makes
later checks meaningless (a JSON syntax error, a limit, an unsupported `format`) stops early.
Each diagnostic is:

```jsonc
{
  "severity": "error",                       // or "warning"
  "code": "type_mismatch",                   // stable code below
  "pointer": "/hyperparameters/head_dim/expr",  // RFC 6901 pointer into the .polyp; "" is the whole file
  "message": "`/` gives a float; use `//` for an int",  // human-readable
  "graph": null,                             // graph name, for diagnostics about a graph (§9.4)
  "graph_pointer": null,                     // pointer into the instantiated graph, for Graph IR diagnostics
  "node": null,                              // node id, as in graph-ir.md §4
  "tensor": null                             // param or model tensor name (§10)
}
```

Codes are stable `snake_case` strings; new codes may be added. The kind is the
`polypous::ErrorKind` ([public-api.md §2](public-api.md#2-wrapper-friendliness-rules-binding-for-all-public-items) rule 7)
that `Engine::load` reports (public-api.md §1.5) when the first error has this code.

| Code | Raised when | Kind |
|---|---|---|
| `invalid_json` | Not UTF-8 JSON, a BOM, a duplicate key, a wrong JSON type for a field | `InvalidInput` |
| `document_too_large`, `json_too_deep`, `string_too_long`, `too_many_items` | A limit of §3.3 | `InvalidInput` |
| `unsupported_format` | `format` or `format_version` (§3.2) | `InvalidInput` |
| `unknown_field`, `missing_field` | A field this spec doesn't define; a required field is absent | `InvalidInput` |
| `invalid_value` | A field's value is outside its allowed set (an enum, a range, a float for an integer) | `InvalidInput` |
| `invalid_id`, `reserved_id` | §4.1 | `InvalidInput` |
| `invalid_version`, `invalid_version_req` | §4.2 | `InvalidInput` |
| `unsupported_polypous_version`, `unsupported_opset` | §4.3: this Polypous can't run the definition | `UnsupportedModel` |
| `expression_syntax`, `template_syntax`, `expression_too_complex` | §5.1, §5.2 | `InvalidInput` |
| `unknown_name`, `unknown_function`, `type_mismatch`, `invalid_arguments` | §5.3–§5.6 (static checks) | `InvalidInput` |
| `invalid_hyperparameter`, `hyperparameter_cycle` | §8.1, §8.4 | `InvalidInput` |
| `metadata_missing`, `metadata_type` | §8.2, §8.3: the model lacks a value or has one of the wrong type | `UnsupportedModel` |
| `evaluation_error` | §5.7: overflow, division by zero, a non-finite float, an index or domain error | `UnsupportedModel` |
| `check_failed` | §8.5 | `UnsupportedModel` |
| `unknown_graph`, `invalid_when`, `invalid_expand` | §9 (`invalid_when` also for a node with `when` whose `id` contains `$`, §9.3) | `InvalidInput` |
| Graph IR codes (graph-ir.md §4.2) | An instantiated graph is invalid (§9.4), with `graph` and `graph_pointer` set | `UnsupportedModel` |
| `unmatched_rule`, `ambiguous_param`, `invalid_transform` (static) | §10 | `InvalidInput` |
| `unmapped_param`, `missing_source_rule`, `missing_tensor`, `invalid_transform`, `weight_shape_mismatch`, `unsupported_weight_dtype` | §10.6: the model doesn't fit the weight map | `UnsupportedModel` |
| `unknown_task`, `unknown_component`, `invalid_component`, `pipeline_graph_mismatch` | §11 | `InvalidInput` |
| `unsupported_tokenizer`, `chat_template_error` | The model's tokenizer or chat template can't be used ([pipelines.md §2.3, §2.4](pipelines.md#23-tokenizer)) | `UnsupportedModel` |
| `no_matching_definition` | §7.2 | `UnsupportedModel` |
| `ambiguous_definition`, `unknown_definition`, `duplicate_definition` | §7.2, §7.3 | `InvalidInput` |
| Warning `unmapped_tensor` | §10.5 | — |
| Warning `dequantized_weight` | §10.4: a quantized tensor is dequantized when loading | — |
| Warning `not_matched` | `polyp validate --weights` with a definition whose `match` doesn't select the model (§13) | — |

`InvalidInput` means the definition (or the registry) is at fault; `UnsupportedModel` means the
definition is fine but this model doesn't fit it, or this Polypous can't run it.

### 3.5 JSON Schema

A JSON Schema (draft 2020-12) of the file is generated from the Rust types with `schemars` (owner
decision D10 for M3) and committed as `docs/schemas/polyp-v1.schema.json` by the implementation
task. A test regenerates it and fails if the committed file differs. The schema checks structure
(fields, JSON types, enums, simple ranges); graph templates are typed as objects, expressions as
strings, and everything semantic (expressions, references, instantiation) is this spec's job. A
file that the schema rejects is never valid; a file it accepts may still be invalid.

## 4. Header

### 4.1 Ids

`id` is 3–128 bytes: two or more segments joined by `.`, each segment `[a-z0-9][a-z0-9_-]*`
(`invalid_id` otherwise). The prefix `polypous.` is reserved for the definitions shipped with
Polypous (§13): registering a file whose `id` starts with `polypous.` is `reserved_id` unless a
built-in definition with the same id exists (then it can only be a newer version of it, §7.3).
`polyp validate` accepts any id.

### 4.2 Versions and version requirements

- `version` is a semantic version `MAJOR.MINOR.PATCH` with an optional pre-release
  `-IDENT(.IDENT)*` (identifiers `[0-9A-Za-z-]+`, numeric ones without leading zeros) and no build
  metadata; each number fits in `u64` and has no leading zeros (`invalid_version`). Versions are
  ordered by Semantic Versioning 2.0.0 precedence (a pre-release is lower than its release).
- A **version requirement** is 1–8 comparators separated by `,` (spaces around them are ignored).
  A comparator is an operator followed by a full `MAJOR.MINOR.PATCH` without pre-release:

  | Comparator | Matches |
  |---|---|
  | `=V` | exactly `V` |
  | `>V`, `>=V`, `<V`, `<=V` | by precedence |
  | `^V` | `>=V` and below the next version that changes the leftmost non-zero part: `^1.2.3` = `>=1.2.3, <2.0.0`; `^0.2.3` = `>=0.2.3, <0.3.0`; `^0.0.3` = `>=0.0.3, <0.0.4` |
  | `~V` | `>=V, <MAJOR.(MINOR+1).0` |

  A requirement matches a version that every comparator matches. Anything else is
  `invalid_version_req`. These are Cargo's rules for full versions.

### 4.3 `requires`

| Field | Type | Required | Meaning |
|---|---|---|---|
| `polypous` | version requirement | yes | Must match this Polypous's version, the workspace package version in `Cargo.toml` (pre-release builds count as their release); otherwise `unsupported_polypous_version`, naming both. Before the first release that version is `0.0.0`, which `^0.1.0` (as in §2's example) doesn't match; definitions written now use, for example, `>=0.0.0` |
| `opsets` | object: opset name → integer version | yes | Every opset this Polypous doesn't support at that version is `unsupported_opset`. Every opset a graph template declares (its `opsets`) must be listed here with the same version (`invalid_value`, pointer to the template's `opsets`) |

## 5. Expressions

A small, pure, total expression language. Expressions read hyperparameters, a few values of the
model source and of the load options; they have no loops, no user-defined functions, no
assignment and no I/O.

### 5.1 Where expressions appear

- **Bare expressions** are whole JSON strings in `expr` fields (§8.1, §8.5) and `when` fields (§9.3,
  §10.1), without `${…}`.
- **Template strings** are JSON strings in the fields this spec marks as templated (graph
  templates, weight rules, `pipeline`, `from` keys, string `default`s, `checks` messages). In them:
  - `${expr}` is an expression. It ends at the first `}` that is outside a string literal of the
    expression. `$$` is a literal `$`. Any other `$`, an unterminated `${`, or an empty `${}` is
    `template_syntax`.
  - **Whole-string expression:** a string that consists of exactly one `${expr}` and nothing else
    (no spaces around it) takes the expression's value and type: an `int` becomes a JSON integer, a
    `float` a JSON number, a `bool` a JSON boolean, a `string` a JSON string, an `int[]` or `float[]`
    a JSON array of numbers, a `string[]` a JSON array of strings. So `"count": "${n_layers}"` is the
    integer `32`.
  - **Interpolation:** otherwise each `${expr}` must have type `int` (written in decimal, with `-`
    for negatives) or `string` (inserted as is); any other type (also an array) is
    `type_mismatch`. The result is a string.
  - Object keys are never templated.
- In all other strings `$` has no meaning.

### 5.2 Grammar

Tokens (whitespace between tokens is space, tab, CR or LF and is ignored):

```
INT     = "0" | [1-9] [0-9]*                     value ≤ 2^63 − 1 (no negative literals: "-" is an operator)
FLOAT   = INT "." [0-9]+ [EXP] | INT EXP          parsed to the nearest f64, must be finite
EXP     = ("e" | "E") ["+" | "-"] [0-9]+
STRING  = "'" { CHAR | "\\\\" | "\\'" } "'"       CHAR: any character except "'", "\" and U+0000–U+001F
NAME    = [a-z_] [a-z0-9_]*                      1–64 bytes
ATNAME  = "@" NAME { "." NAME }                  §5.6
OPERATORS: + - * / // % ** == != < <= > >= && || ! ? : ( ) [ ] ,
```

A backslash in a string literal may only be followed by `\` or `'`. Any other character is
`expression_syntax`. (The expression is itself inside a JSON string, so JSON escapes are decoded
first: the expression `'a\'b'` is written `"'a\\'b'"` in the file.)

Syntax, lowest precedence first:

```
expr     = cond
cond     = or [ "?" cond ":" cond ]                 right-associative: a ? b : c ? d : e = a ? b : (c ? d : e)
or       = and { "||" and }                         left
and      = eq { "&&" eq }                           left
eq       = rel [ ("==" | "!=") rel ]                non-associative: a == b == c is an error
rel      = add [ ("<" | "<=" | ">" | ">=") add ]    non-associative
add      = mul { ("+" | "-") mul }                  left
mul      = unary { ("*" | "/" | "//" | "%") unary } left
unary    = ("-" | "!") unary | power
power    = postfix [ "**" unary ]                   right-associative; -2 ** 2 = -(2 ** 2); 2 ** -1 parses
postfix  = primary { "[" expr "]" }
primary  = INT | FLOAT | STRING | "true" | "false" | NAME | ATNAME
         | NAME "(" [ expr { "," expr } ] ")" | "(" expr ")"
```

An expression is at most 4,096 bytes, and its syntax tree at most 64 levels deep (each grammar rule
application that nests counts one level); the parser stops at the limit instead of recursing
further (`expression_too_complex`). A parse error is `expression_syntax` with the byte offset in the
message.

### 5.3 Types and conversions

| Type | Values |
|---|---|
| `int` | `i64` |
| `float` | IEEE 754 binary64, always finite |
| `bool` | `true`, `false` |
| `string` | UTF-8, ≤ 65,536 bytes |
| `int[]`, `float[]`, `string[]` | Arrays from model metadata (§8.2) or a literal `default` (§8.1), ≤ 65,536 elements; a `string[]`'s elements are `string`s, together ≤ 1 MiB of bytes (§3.3). Expressions have no array literals (§15) |

**Implicit conversions:** only `int` → `float` (round to nearest, ties to even; exact up to
`2^53`), and only where a `float` is expected: an arithmetic operator with a `float` operand, a
comparison with a `float` operand, a function argument declared `float`, a ternary whose other
branch is `float`, a `float` hyperparameter, and `int[]` → `float[]` for a `float[]`
hyperparameter. There is no conversion between strings and numbers, between bools and numbers,
between `string[]` and the number arrays, or from `float` to `int` (use `int`, `floor`, `ceil` or
`round`). A type error is `type_mismatch`.

Every name and function has a known type, so **every expression is type-checked when the
definition is validated, without a model** (`polyp validate` without `--weights`): each
hyperparameter's `expr` against its declared type (an `int` expression for a `float`
hyperparameter is allowed), each `when` and `checks` `expr` as `bool`, each interpolation as `int`
or `string`. Whole-string expressions have the expression's type; the field they land in is
checked by the Graph IR or this spec after substitution.

### 5.4 Operators

| Operators | Operands → result | Semantics |
|---|---|---|
| `+` `-` `*` | `int`, `int` → `int`; with a `float` → `float` | `int`: checked, overflow is `evaluation_error`. `float`: IEEE 754, round to nearest |
| `+` | `string`, `string` → `string` | Concatenation |
| `/` | numbers → `float` | True division in `float` (Python 3's `/`). A zero divisor is `evaluation_error` |
| `//` `%` | `int`, `int` → `int` | Floor division and its remainder, `a % b = a - b * (a // b)` (Python's; `%` has the sign of `b`). A zero divisor and `i64::MIN // -1` are `evaluation_error`. `float` operands are `type_mismatch` |
| `**` | `int`, `int` → `int`; with a `float` → `float` | `int`: exponent ≥ 0 (else `evaluation_error`), checked. `float`: `powf` |
| unary `-` | number → same type | `int`: checked (`-i64::MIN` is `evaluation_error`) |
| `==` `!=` | two numbers, two strings, two bools, two number arrays (`int[]`, `float[]`), two `string[]` → `bool` | Numbers compare by mathematical value (an `int` and a `float` are compared exactly, without rounding); `-0.0 == 0.0`. Strings by bytes, arrays element-wise with equal lengths. Other pairs (a `string[]` and a number array, an array and a scalar) are `type_mismatch` |
| `<` `<=` `>` `>=` | two numbers or two strings → `bool` | Numbers by mathematical value, strings by byte order |
| `&&` `\|\|` | `bool`, `bool` → `bool` | Short-circuit: the right side isn't evaluated when the left decides |
| `!` | `bool` → `bool` | |
| `c ? a : b` | `c`: `bool`; `a`, `b` of the same type, or `int` and `float` (→ `float`) | Only the chosen branch is evaluated |
| `a[k]` | `int[]`, `float[]` or `string[]`, `int` → element (`int`, `float`, `string`) | `0 ≤ k < len(a)`, else `evaluation_error` |

**Floats:** every `float` result must be finite: a result that is NaN or ±∞ is `evaluation_error`
(so `1.0 / 0.0` and `10.0 ** 400` fail instead of propagating). `+ - * / sqrt` and the conversions
are correctly rounded and therefore identical on every platform; `**` with a `float` operand uses
the platform's `pow`, which may differ in the last bit. Definitions should prefer `1 / sqrt(x)`
over `x ** -0.5` where the bit matters (an attention `scale`).

### 5.5 Functions

Functions are a fixed catalog. A call to any other name is `unknown_function`; a wrong number or
type of arguments is `invalid_arguments`.

| Function | Arguments → result | Domain and errors |
|---|---|---|
| `min(x1, …, xn)`, `max(x1, …, xn)` | 2–16 numbers → `int` if all are `int`, else `float` | — |
| `min(a)`, `max(a)` | `int[]` or `float[]` → element type | `a` non-empty, else `evaluation_error`. A `string[]` is `invalid_arguments` |
| `sum(a)` | `int[]` → `int` (checked); `float[]` → `float` (left to right) | A `string[]` is `invalid_arguments` |
| `len(x)` | `int[]`, `float[]`, `string[]` → number of elements; `string` → number of bytes | — |
| `cycle_mismatch(a, x1, …, xn)` | `int[]`, `float[]` or `string[]`, then 1–16 values of its element type (an `int` converts to `float` for a `float[]`, §5.3) → `int` | The smallest `k` with `a[k] != x[k % n]` (§5.4's `!=`), or `-1` if `a` repeats the pattern `x1, …, xn` (also for an empty `a`, and when `a` is shorter than the pattern and matches its start). It checks a per-layer list against an alternation: `cycle_mismatch(layer_types, 'sliding_attention', 'full_attention') == -1`. No other argument list is valid (`invalid_arguments`), so 17 pattern values, a `float` for an `int[]` or a pattern of another type are static errors |
| `abs(x)` | `int` → `int` (checked); `float` → `float` | — |
| `floor(x)`, `ceil(x)`, `round(x)` | number → `int` | `round` rounds half to even (Python 3's `round`). The result must fit in `i64` |
| `int(x)` | number → `int` | Truncates toward zero (Python's `int`); must fit in `i64` |
| `float(x)` | number → `float` | — |
| `sqrt(x)` | number → `float` | `x ≥ 0`, else `evaluation_error`; correctly rounded |
| `source()` | → `string` | `"gguf"` or `"hf"` (§6) |
| `has_meta(key)` | `string` → `bool` | GGUF: the metadata key exists. HF: the key path (§6.2) exists in `config.json` with a non-null value |
| `has_tensor(name)` | `string` → `bool` | The source has a tensor with exactly this name (all shards of a sharded checkpoint) |
| `tensor_dim(name, d)` | `string`, `int` → `int` | Dim `d` of the tensor's shape in graph order (GGUF's reversed `ne` order undone, formats.md §2). A missing tensor or `d` outside `[0, rank)` is `evaluation_error` |

`source`, `has_meta`, `has_tensor` and `tensor_dim` need a model source; without one (`polyp
validate` without `--weights`) they are only type-checked.

### 5.6 Names

- **Hyperparameters** (§8), by name: `[a-z_][a-z0-9_]*`, 1–64 bytes, and not `true`, `false`, `i`
  or a function name of §5.5 (`invalid_hyperparameter`). An undefined name is `unknown_name`.
- **`i`**, type `int`: the index of an expanded param (§9.2) or of a weight rule (§10.2). It is
  defined only in those places; elsewhere it is `unknown_name`.
- **`@`-names** are values that Polypous provides:

  | Name | Type | Value |
  |---|---|---|
  | `@tokenizer.vocab_size` | `int` | The number of token ids of the model's tokenizer ([pipelines.md §2.3](pipelines.md#23-tokenizer)): GGUF: the length of `tokenizer.ggml.tokens`; HF: one more than the largest id in `tokenizer.json` (model vocabulary and added tokens). `metadata_missing` if the source has no tokenizer |
  | `@load.compute_dtype` | `string` | The load's compute dtype: `"f32"`, `"f16"` or `"bf16"` (public-api.md §1.5, `LoadOptions`) |
  | `@load.kv_cache_dtype` | `string` | The load's KV cache dtype (`LoadOptions.kv_cache_dtype` resolved: `"f16"`, `"f32"` or `"bf16"`) |
  | `@load.index_dtype` | `string` | `"i64"` if the load's device supports `i64` values (graph-ir.md §2.2), else `"i32"` |

  Without a load (`polyp validate`), the `@load` names have the options' values given to it
  (defaults `"f32"`, `"f16"`, `"i64"`). Any other `@`-name is `unknown_name`.

### 5.7 Evaluation

- Evaluation is **total**: it never panics, never loops and never allocates more than the limits
  allow. Its work is bounded by the size of the syntax tree (≤ 4,096 bytes of source) times the
  largest array (65,536 elements) for `min`, `max`, `sum`, `cycle_mismatch` and `==` on arrays
(a `string[]` comparison reads at most its 1 MiB of string bytes).
- Every failure is `evaluation_error` naming the sub-expression and the values (for example
  `n_heads // n_kv_heads: division by zero (n_kv_heads = 0)`), with the pointer of the field.
- Evaluation is deterministic: the same expression with the same model and options gives the same
  value (up to the last bit of `**` with a `float` operand, §5.4).

## 6. Model sources

A model source is the set of files a definition reads. Two kinds exist in v1; `source()` returns
the kind's name, `match` alternatives (§7) and weight rules (§10) name it.

### 6.1 `gguf`

A single GGUF file ([formats.md](formats.md) §2, specified with M3's GGUF reader). The reader gives
the metadata (key → typed value) and the tensor list (name, GGUF type, shape in graph order, byte
range) after validating the whole header. Split GGUF files (`-00001-of-0000N.gguf`) are not
supported in v1 (formats.md decides).

### 6.2 `hf`

A Hugging Face model directory:

| File | Required | Use |
|---|---|---|
| `config.json` | yes | Metadata for `match`, `from` and `has_meta` |
| `model.safetensors.index.json` and its shards, or `model.safetensors` | yes | Tensors (formats.md §1, §1.5). If the index exists, it is used and `model.safetensors` is ignored. Other weight files (`*.bin`, `*.pt`, `*.pth`) are never read: they can contain code ([ADR-0006](../adr/0006-polyp-files-are-data-only.md)) |
| `tokenizer.json` | for text generation | [pipelines.md §2.3](pipelines.md#23-tokenizer) |
| `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json` | no | [pipelines.md §2.3, §2.4](pipelines.md#23-tokenizer) |

**Reading JSON files of the directory** (`config.json`, `tokenizer_config.json`,
`generation_config.json`, the index): each must be a UTF-8 JSON object of at most 1 MiB
(`tokenizer_config.json`: 16 MiB; `tokenizer.json`: 64 MiB), with nesting ≤ 128 and no duplicate
keys. A violation is `UnsupportedModel` naming the file (`metadata_type` for `config.json`). A
missing required file is `UnsupportedModel` (`metadata_missing`) naming it; an unreadable one is
`Io`.

**Key paths into `config.json`:** a key path is one or more object keys joined by `.`
(`rope_scaling.factor`). Each segment must be a non-empty key of the object reached so far; a key
that itself contains `.` can't be addressed. A path that reaches a missing key, a non-object before
its last segment, or a JSON `null` is **absent**.

## 7. `match` and the registry

### 7.1 Alternatives and conditions

`match` is a list of alternatives. Each alternative is an object:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `source` | `"gguf"` \| `"hf"` | yes | The source kind it applies to |
| `metadata` | object: GGUF key → value or array of values | `gguf` only | Each entry is one condition |
| `config` | object: key path (§6.2) → value or array of values | `hf` only | Each entry is one condition |
| `tensors` | array of tensor names | no | Each name is one condition: the tensor exists |

An alternative has 1–64 conditions (`invalid_value` for none). A value is a JSON string, integer,
float or boolean; an array lists 1–64 allowed values. A `metadata` or `config` condition is
**satisfied** when the key exists (non-null) and its value equals one of the listed values: a
string equals a string; an integer equals any GGUF integer type or JSON integer of the same value;
a float equals a float of the same value; a boolean equals a boolean. If the model's value is an
array of strings (GGUF `ARRAY[STRING]`, a JSON array such as `architectures`), the condition is
satisfied when any element equals a listed value. Values of other types never satisfy it (no
error). An alternative **matches** when its `source` is the model's kind and all its conditions
are satisfied.

### 7.2 Resolution

`Engine::load` (public-api.md §1.5) chooses the definition:

1. **By request.** If `LoadOptions.definition` names an id, the registered definition with that id
   is used (`unknown_definition` if there is none); if it names a file, that file is read and
   validated (§3) and used without registering it. `match` is not evaluated; the definition must
   still have weight rules for the source (§10.6).
2. **Otherwise by match.** Every registered definition is scored: its score is the largest number
   of conditions of an alternative that matches, and it is a candidate if any alternative matches.
   - No candidate: `no_matching_definition` (`UnsupportedModel`), naming the source kind and its
     `general.architecture` (GGUF) or `model_type` (HF) when present.
   - The candidate with the highest score is chosen.
   - Several candidates with the highest score: `ambiguous_definition` (`InvalidInput`), listing
     each id, version and origin (built-in, or the registered file). The app resolves it by
     choosing an id.

The choice is logged at `info` with the id, version, origin and score, and reported as the
`definition_selected` load event (public-api.md §1.5).

### 7.3 The registry

Each `Engine` has its own registry (no global state, public-api.md §2 rule 9):

- **Built-in definitions** are the files of `polyps/` (§13), compiled into `polypous-polyp`. They
  are parsed and validated when an `Engine` is created; a built-in that doesn't validate is a bug,
  caught by a test that validates every file of `polyps/`.
- **`Engine::register_polyp(path)`** adds a file, or every `*.polyp` file directly inside a
  directory (not recursive; at most 1,024 files, in byte order of their names).
  **`Engine::register_polyp_json(text)`** adds one definition from a string. Every file is read and
  validated first; if any has an error, the call fails and registers nothing (`InvalidInput` with
  the file and its diagnostics).
- **One definition per id.** A new definition replaces a registered one with the same id only if
  its `version` is higher; the replacement is logged at `info` (`polypous.llama 1.0.0 (built-in)
  replaced by 1.1.0 from …`). A new definition with the same or a lower version than the
  registered one is skipped and logged at `warn`, unless it is byte-for-byte the same file, which
  is skipped silently. Two files of one call with the same id: the higher version wins; equal
  versions with different contents are `duplicate_definition`.
- `register_polyp` returns what it did (public-api.md §1.5: `PolypRegistration`), and
  `Engine::polyps()` lists the registered definitions (id, version, origin, name).

## 8. `hyperparameters` and `checks`

### 8.1 Entries

`hyperparameters` maps names (§5.6) to entries:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `type` | `"int"`, `"float"`, `"bool"`, `"string"`, `"int[]"`, `"float[]"`, `"string[]"` | yes | The value's type |
| `from` | object: source kind → key or array of 1–8 keys (template strings) | one of `from`, `expr` | Read the value from the model (§8.2) |
| `default` | JSON value of the type, or a template string | only with `from` | Used when `from` finds nothing for the model's source (§8.2) |
| `expr` | bare expression | one of `from`, `expr` | Computed from other names |

An entry with both or neither of `from` and `expr`, or `default` without `from`, is
`invalid_hyperparameter`. A literal `default` must have the entry's type (an integer for a `float`
is converted, §5.3), else `invalid_hyperparameter`; for an array type it is a JSON array of the
element type (`[]` fits every array type; the strings of a `string[]` are literal, not templated,
and within §3.3's `string[]` limits). A string `default` is a template string, so `"${n_heads}"` is
a whole-string expression of type `int` and `"llama"` a literal string (of type `string`, so not a
default for a `string[]`).

### 8.2 `from`

For the model's source kind, the keys of `from` are tried in order; each key is a template string
(so `"${arch}.block_count"` depends on `arch`). The first key that is present gives the value. If
no key is present, or `from` has no entry for the source kind, the `default` is used; without a
default the error is `metadata_missing` naming the keys tried and the source.

**GGUF metadata** → hyperparameter types:

| GGUF type | Allowed hyperparameter types |
|---|---|
| `UINT8`, `INT8`, `UINT16`, `INT16`, `UINT32`, `INT32`, `INT64` | `int`, `float` |
| `UINT64` | `int` (above `2^63 − 1` is `metadata_type`), `float` |
| `FLOAT32`, `FLOAT64` | `float` (an `f32` widens exactly to `f64`) |
| `BOOL` | `bool` |
| `STRING` | `string` (≤ 65,536 bytes) |
| `ARRAY` of an integer type | `int[]`, `float[]` |
| `ARRAY` of `FLOAT32`/`FLOAT64` | `float[]` |
| `ARRAY` of `STRING` | `string[]` |
| An empty `ARRAY` (any element type) | `int[]`, `float[]`, `string[]` |

Any other combination (a `FLOAT32` for an `int`, an array of strings for an `int[]`, an array of
numbers for a `string[]`, a nested array, an array past §3.3's limits, a non-finite float) is
`metadata_type` naming the key, its GGUF type and the hyperparameter's type. The length of an array
is checked from the header before its elements are read; a `string[]`'s element and total byte
limits are checked element by element, so at most 1 MiB of strings is copied.

**HF `config.json`** key paths (§6.2) → types: a JSON integer gives `int` or `float`; any other
JSON number gives `float` only (so `4096.0` is not an `int`); `true`/`false` give `bool`; a string
gives `string`; an array of JSON integers gives `int[]` or `float[]`; an array of numbers with a
non-integer gives `float[]`; an array of strings gives `string[]`; an empty array gives any array
type. Anything else (an object, a mixed array such as `["a", 1]`, an array with a `null` or a
nested array, an array past §3.3's limits) is `metadata_type`. An absent path (also `null`) is not
present, so the next key or the `default` is used.

### 8.3 Derived values

`@`-names (§5.6) are values, not metadata keys: a definition uses them in expressions
(`"vocab": { "type": "int", "expr": "@tokenizer.vocab_size" }`), never as a `from` key. A model
whose tokenizer metadata is missing when `@tokenizer.vocab_size` is evaluated gives
`metadata_missing`.

**A model's names to the IR's generic ones.** The IR names algorithms generically (ADR-0016);
the names a model file uses for them are mapped by the definition, as data, never by code. For
example, transformers' `rope_type: "llama3"` is NTK-by-parts interpolation, `transformer.rope`'s
`scaling: "ntk_by_parts"` (graph-ir.md §3.4.1), so a definition reads the value and chooses the
node variant with it (§9.6):
`"rope_type": { "type": "string", "from": { "hf": ["rope_parameters.rope_type", "rope_scaling.rope_type"] }, "default": "default" }`
and `"ntk_by_parts": { "type": "bool", "expr": "rope_type == 'llama3' && !has_ff" }`, with
`"scaling": "ntk_by_parts"` on the node that `"when": "ntk_by_parts"` selects.

### 8.4 Order of evaluation

A hyperparameter **depends on** every name in its `expr`, in the `${…}` of its `from` keys and in
its string `default`. Hyperparameters are evaluated in a topological order of these dependencies
(ties in the order the file lists them). A cycle is `hyperparameter_cycle`, reported once with the
names of the cycle in order (`a → b → a`), at definition validation. A `default` is evaluated only
when it is used, so a default may refer to names that are only valid in that case.

### 8.5 `checks`

`checks` is a list of conditions the model must meet, evaluated in order after every
hyperparameter, with the model source:

| Field | Type | Required | Meaning |
|---|---|---|---|
| `expr` | bare expression of type `bool` | yes | Must be true |
| `message` | template string | yes | 1–1,024 bytes after interpolation, shown to the user when `expr` is false |

The first false check stops loading with `check_failed` (`UnsupportedModel`), whose message is
the interpolated `message`. `polyp validate --weights` reports every failing check.

## 9. `graphs`

`graphs` maps graph names (`[a-z][a-z0-9_]*`, 1–64 bytes) to **graph templates**. A template is a
Graph IR document ([graph-ir.md §2](graph-ir.md#2-document-structure-json)) in which every string
outside `meta` is a template string (§5.1), plus the template fields below. After instantiation
(§9.4) nothing of the template remains: the result is a plain graph, validated like any other.

### 9.1 Template fields

| Where | Field | Meaning |
|---|---|---|
| Param entry | `expand` | Template string giving an `int` count: the entry stands for `count` params (§9.2) |
| Param entry | `when` | Bare expression (`bool`): the param exists only if true |
| Node (op or `repeat`, in any scope) | `when` | Bare expression (`bool`): the node exists only if true (§9.3) |
| Node | `else` | Where references to a removed node go (§9.3) |

`when` in a `repeat` body is evaluated once for all iterations: `i` is not defined there.

### 9.2 Expanded params

The Graph IR requires every expanded param name (`params_prefix(i) + n`, graph-ir.md §2.6) to be
declared. A template declares them with `expand`:

- A param entry with `expand` must contain `{i}` exactly once in its `name` (`invalid_expand`), and
  one without `expand` must not contain it. The count is `0`–`65,536` (`invalid_expand`).
- The entry becomes `count` param entries, `i = 0 … count − 1` in order, with `{i}` in `name`
  replaced by `i` in decimal, and `i` defined in the entry's other template strings (`shape`, …)
  and in its `when`.
- `expand` and `when` are evaluated before the params are created, and the total number of params
  of the graph after expanding is computed from the counts and checked (§3.3) before any of them
  is created.

### 9.3 `when` and `else`

- A node whose `when` is false is removed with everything it contains (a `repeat`'s body).
  Template strings inside a removed node, except its `else`, are never evaluated, so they may use
  values that are only valid when the node exists.
- `else` says what references to the removed node become. For a node with one output port `out`:
  a value reference (template string). For a `repeat` or a multi-output op: an object from port
  (carry) name to a value reference, with an entry for every port that is referenced.
- Every reference to the removed node (`"id"` or `"id:port"`) anywhere in the graph (inputs of
  other nodes, `carry`, `carry_out`, `state_updates`, `outputs`) is replaced by the `else` value
  for its port. A referenced port without an `else` entry, or a removed node without `else` that
  is still referenced, is `invalid_when` at the reference. `else` may refer to another removed
  node; the chain is followed (at most 64 steps), and a cycle is `invalid_when`.
- A node without `when` always exists; `else` without `when` is `invalid_when`.
- **The `id` of a node with `when` is a literal:** a plain string without `$` (so no `${…}`),
  else `invalid_when` at the `id`. References to a removed node are found by its id, and a removed
  node's template strings are never evaluated, so its id must be known without evaluating
  anything. (`{i}` is no substitution in node ids: it would be an invalid Graph IR name.)
- A param whose `when` is false is not declared. References to it are graph errors after
  instantiation, so nodes that use it need a `when` of their own (or a templated param name, as
  `head` in §2).

### 9.4 Instantiation

Given the hyperparameters, the model source and the load options, each graph template is
instantiated in this order:

1. Remove `_comment` fields (§3.1).
2. Evaluate every node's `when`, in document order (depth-first into bodies), and remove the nodes
   that are false (§9.3). Evaluate every param entry's `expand` and `when`, check the param count
   (§3.3), and create the params (§9.2).
3. Substitute every template string of the remaining document (§5.1) except inside `meta` values,
   and also the `else` values of the removed nodes. Whole-string expressions take their JSON type.
4. Replace the references to removed nodes by their `else` values (§9.3).
5. Remove the template fields (`expand`, `when`, `else`).
6. Check the graph-ir.md §4.3 limits on the result, then **validate** it (graph-ir.md §4) with the
   load's compute dtype. Every Graph IR diagnostic becomes a diagnostic with the Graph IR's code,
   `graph` set to the graph's name, `graph_pointer` its pointer into the instantiated graph, and
   `pointer` the template location it came from (the node, param entry or field; for an expanded
   param, its template entry).

Failures in steps 2–3 are the expression codes (§5) at the template's pointer.

### 9.5 `{i}` and `${…}`

- In graph templates, `{i}` (without `$`) is the Graph IR's own placeholder in `params_prefix` and
  `state_prefix` (graph-ir.md §2.6). Template substitution leaves it alone, and the runtime
  replaces it per iteration.
- In expanded params (§9.2) and weight rules (§10), `{i}` in `name`, `param` and the source names
  is shorthand for `${i}`, the polyp layer's index. Elsewhere in those entries, `i` is used in
  expressions (`"blk.${2 * i + 1}.attn_q.weight"`).
- `${i}` anywhere else is `unknown_name`.

### 9.6 Patterns for M3's model families (informative)

How definitions express what M3's families need, with the IR of graph-ir.md §3.4:

- **RoPE style per source.** `transformer.rope`'s `style` follows the weights (graph-ir.md
  §3.4.1): llama.cpp's converter permutes the `q`/`k` rows of Llama-architecture models, so a GGUF
  file needs `interleaved` and transformers' checkpoint `rotate_half`. One `llama.polyp` sets it
  with a hyperparameter, `"rope_style": { "type": "string", "expr": "source() == 'gguf' ? 'interleaved' : 'rotate_half'" }`,
  and `"style": "${rope_style}"`. No weight is permuted when loading, so quantized `q`/`k`
  weights stay quantized. (Qwen2, Gemma 2 and Phi-3 GGUF files keep transformers' order:
  `rotate_half` from both sources.)
- **Gemma 2's alternating layers.** The Graph IR infers a `repeat` body once for all iterations, so
  an attribute can't change with the iteration (graph-ir.md §3.5). Gemma 2 alternates a sliding
  window layer (even index) and a global layer (odd index), so its `repeat` body holds **two
  layers**, `a` (`mask: "sliding"`, `window: "${sliding_window}"`) and `b` (`mask: "causal"`),
  with `"count": "${n_layers // 2}"` and a check `n_layers % 2 == 0` (every Gemma 2 size has an
  even count: 26, 42, 46). The weight map names the file's layers `2i` and `2i + 1`:

  ```json
  { "param": "layers.{i}.a.attn_q.weight", "gguf": "blk.${2 * i}.attn_q.weight",
    "hf": "model.layers.${2 * i}.self_attn.q_proj.weight" },
  { "param": "layers.{i}.b.attn_q.weight", "gguf": "blk.${2 * i + 1}.attn_q.weight",
    "hf": "model.layers.${2 * i + 1}.self_attn.q_proj.weight" }
  ```

  This needs no IR change. The per-layer KV caches are four body state entries (`a_k`, `a_v`,
  `b_k`, `b_v`) with `state_prefix` `layers.{i}.`.
  `polyps/gemma2.polyp` (#153) does exactly this: its params are `layers.{i}.a.<name>` and
  `layers.{i}.b.<name>` (`expand` `${n_layers // 2}`), its body nodes `a_…` and `b_…`, and an odd
  `n_layers` is `check_failed` (`UnsupportedModel`) with the message that the layers can't be
  paired. A GGUF file's `gemma2.attention.sliding_window_pattern` must be absent or `2` (llama.cpp's
  default for Gemma 2: even layers sliding), else `check_failed`. transformers' `layer_types` (#248;
  owner decision 4 on its plan) is the hyperparameter
  `{ "type": "string[]", "from": { "hf": "layer_types" }, "default": [] }`, and when the config has
  it (`has_meta('layer_types')`) two checks apply: `len(layer_types) == n_layers` (message
  `config.json's layer_types has N entries for M layers.`), and `layer_types_mismatch == -1`, where
  `layer_types_mismatch` is `cycle_mismatch(layer_types, 'sliding_attention', 'full_attention')`
  (§5.5), the alternation the graph builds and transformers' default; the message names the first
  layer that differs, its value and the value the alternation needs there. Both fail with
  `check_failed` (`UnsupportedModel`); a non-string element is `metadata_type`. Other patterns
  would need another `repeat` body and are out of scope.
- **Attributes that exist only in some models** (Mistral v0.1's sliding window): the Graph IR rejects `window` without `mask: "sliding"`, so the template has two
  attention nodes, one with `"when": "sliding_window > 0"` and one with `"when": "sliding_window == 0"`,
  each with `else` naming the other.
- **Mistral** (owner decision on PR 206): `mistral.polyp` matches HF only
  (`{ "source": "hf", "config": { "model_type": ["mistral"] } }`), and `llama.polyp`'s HF match is
  `model_type` `llama` alone. The converter at the D4 commit writes Mistral GGUF files as
  `general.architecture` `llama` with no Mistral-only key (Mistral v0.3's community file differs from
  a Llama 2 file only in values such as `general.name` and `llama.vocab_size`; the tiny `mistral_swa`
  GGUF has no `general.name`), and `match` compares values only (§7.1), so Mistral GGUF files load
  through `llama.polyp`, whose values stay Mistral-compatible (pipelines.md §2.3.6, §2.3.7).
  Selecting `mistral.polyp` for a GGUF is explicit only (`LoadOptions.definition:
  "polypous.mistral"`, §7.2), so the file has GGUF rules and values too. Its window is the
  hyperparameter `{ "type": "int", "from": { "hf": "sliding_window" }, "default": 0 }`:
  `config.json`'s `sliding_window` is an integer or null, and null or absent is full attention
  (§8.2); GGUF files have no window key, so a GGUF loads as full attention, which is what llama.cpp
  does with them (testing-strategy.md §3.13). The two attention variants are those of the previous
  item.
- **Qwen2 and Qwen2.5** (`qwen2.polyp`, #152; the window, RoPE-scaling and `vocab` rules below are
  owner decisions on PR 246): `match` GGUF `general.architecture` `qwen2` and HF
  `model_type` `qwen2` (neither is Llama's or Mistral's, so the definitions never select each
  other's files; Qwen2-MoE and Qwen2-VL have other values and aren't matched). The `q`/`k`/`v`
  projections have biases (`nn.linear`'s `bias`, GGUF `blk.{i}.attn_q.bias`, HF
  `…self_attn.q_proj.bias`), `o_proj` has none; RoPE is `rotate_half` from both sources (the item
  above); `head_dim` is `hidden // n_heads` (neither source has a key). **Full attention only:**
  transformers applies Qwen2's sliding window only when `use_sliding_window` is true and
  `sliding_window` is set, and then to the layers that `layer_types` marks `sliding_attention`
  (by default those from `max_window_layers` on), so a model can mix full and sliding layers.
  No Qwen2 or Qwen2.5 checkpoint enables it (their configs have `use_sliding_window: false` with a
  `sliding_window` value) and llama.cpp ignores it, so the definition has one attention node and a
  check, `!use_swa || !has_meta('sliding_window') || (has_meta('layer_types') ?
  cycle_mismatch(layer_types, 'full_attention') == -1 : swa_from >= n_layers)` (`use_swa` from
  `use_sliding_window`, default `false`; `swa_from` from `max_window_layers`, default `n_layers`;
  `layer_types` a `string[]` from `layer_types`, default `[]`), that refuses every config that could
  have a sliding layer with `check_failed` (`UnsupportedModel`) instead of computing full attention
  for it, naming the first such layer. When the config has `layer_types`, it decides (every entry
  must be `full_attention`, as transformers 5 writes into re-saved configs, which therefore load);
  without it, `max_window_layers` does. Whenever `layer_types` is present, a check also requires
  one entry per layer (`len(layer_types) == n_layers`), with the window on or off (owner decision 4
  on #248's plan); a non-string element is `metadata_type`. In the
  same way, a RoPE scaling (HF `rope_type`/`rope_scaling.type`, GGUF `${arch}.rope.scaling.type`)
  other than `default`/`none`, such as Qwen2.5's optional YaRN, is `check_failed`. Its `vocab` is
  the embedding's rows when the file has the tensor and `@tokenizer.vocab_size` otherwise, so a
  vocabulary-only GGUF (testing-strategy.md §3.14) gets through the hyperparameters and checks
  and reports its missing tensors as `missing_tensor`.
- **Gemma 2's attention scale** is `query_pre_attn_scalar^-0.5`. transformers' config has the key;
  GGUF files don't (llama.cpp derives it from the model size). The definition reads
  `"from": { "hf": "query_pre_attn_scalar" }` with a `default` expression for GGUF
  (`hidden // n_heads` for the 46-layer model, else `head_dim`) and sets
  `"scale": "${1 / sqrt(query_pre_attn_scalar)}"`. The rule is llama.cpp's at the reference commit
  (`block_count` 46 is its 27B type; testing-strategy.md §3.13), as data:
  `"default": "${source() == 'gguf' ? (n_layers == 46 ? hidden // n_heads : head_dim) : 0}"`,
  with the check `query_pre_attn_scalar > 0`, so a `config.json` without the key is `check_failed`
  rather than a guessed scale (owner decision on PR 247; the 46-layer branch is tested only on a
  patched GGUF header).
- **Gemma 2's other values** (`gemma2.polyp`, #153). GGUF keys that llama.cpp reads as optional
  get llama.cpp's defaults, so a file loads as llama.cpp loads it: `attention.sliding_window` 4096,
  `attn_logit_softcapping` 50, `final_logit_softcapping` 30, `rope.freq_base` 10000 and
  `rope.freq_base_swa` the `rope.freq_base` (the sliding layers' RoPE base). `config.json` must
  give `sliding_window`, `attn_logit_softcapping`, `final_logit_softcapping` and
  `query_pre_attn_scalar` (each with a `default` that a check rejects: an absent or null key is
  `check_failed` naming it; transformers treats a null softcap as none, which the definition doesn't
  express, and every Gemma 2 checkpoint has all four; owner decision on PR 247). Also checked: `hidden_activation` is
  `gelu_pytorch_tanh` and the RoPE has no scaling. The attention softcap is
  `transformer.attention`'s `softcap`, the final one `core.div`, `core.tanh`, `core.mul` with a
  `[1]` constant (graph-ir.md §3.4.3), and the embedding is multiplied by a `[1]` constant
  `${sqrt(hidden)}` (`float`, so rounded to the compute dtype as transformers' `normalizer`). The
  output projection is the embedding from GGUF (llama.cpp always ties Gemma 2) and when
  `config.json`'s `tie_word_embeddings` is true or absent (transformers' default); then a stored
  `lm_head.weight` is ignored (§10.5), as transformers ignores it (owner decision on PR 247).
- **Gemma's `1 + w` norm weights:** transformers' checkpoints store `w`, llama.cpp's GGUF files
  store `1 + w` already. The HF rule adds 1 (`"hf_transform": [{ "kind": "add", "value": 1 }]`,
  §10.3); the GGUF rule has no transform.
- **Llama 3.1 and 3.2 GGUF files** carry their RoPE scaling (NTK-by-parts, transformers'
  `rope_type: "llama3"`) only as a tensor,
  `rope_freqs.weight` (`F32`, `[rotary_dim / 2]`, the per-frequency divisors that llama.cpp's
  converter computes), and no scaling metadata (checked on community Q4_K_M files of Llama 3.1-8B
  and 3.2-1B and in the converter). `llama.polyp` maps it to `transformer.rope`'s optional param
  `freq_factors` (graph-ir.md §3.4.1), which applies the divisors with `scaling: "none"`:
  the rope nodes live in the `repeat` body, where a param name `n` means `params_prefix(i) + n`
  (graph-ir.md §2.6), so a single root param can't be named there, and the Graph IR has no way to
  pass a param into a body (body nodes may read enclosing *values*, not params). The definition
  therefore declares one expanded param per layer and maps every one to the same file tensor,
  which §10.6 step 3 allows: a param
  `{ "name": "layers.{i}.rope_freqs", "dtype": "float", "shape": ["${rotary_dim // 2}"], "expand": "${n_layers}", "when": "has_tensor('rope_freqs.weight')" }`,
  a rule `{ "param": "layers.{i}.rope_freqs", "gguf": "rope_freqs.weight", "when": "has_tensor('rope_freqs.weight')" }`
  (with the same `when`, else it would be `unmatched_rule` for other files, §10.2), and in the
  body `"params": { "freq_factors": "rope_freqs" }` on the rope nodes. The cost is one small
  `[rotary_dim / 2]` copy per layer (64 `f32` values for Llama 3.1-8B, 32 layers: 8 KiB). The rope
  nodes come in variants chosen by `when`/`else` (§9.3), since attributes and params can't be left out by an
  expression: with `freq_factors` (GGUF with the tensor), with `scaling: "ntk_by_parts"` and its
  four attributes (transformers' Llama 3.1/3.2 checkpoints, whose `config.json` has `rope_scaling`
  or `rope_parameters` with `rope_type: "llama3"`, `factor`, `low_freq_factor`, `high_freq_factor`,
  `original_max_position_embeddings`; the definition maps that value to `ntk_by_parts`, §8.3), and
  plain (Llama 2 and 3, Mistral). Both sources then give the same frequencies up to the `f32`
  rounding of the file's factors (about `1.9e-7` relative for Llama 3.1-8B, graph-ir.md §3.4.1).
- **Tied output projections** (Llama 3.2, Gemma 2, Qwen2-0.5B): one param used by `nn.embedding`
  and `nn.linear`, chosen with a templated param name (`head` in §2); it stays quantized for both
  uses (graph-ir.md §2.2).
- **Phi-3** (#154; `phi3.polyp` matches GGUF `general.architecture` `phi3` and HF `model_type`
  `phi3`, neither of which `llama.polyp` or `mistral.polyp` matches):
  - *Fused projections.* transformers' `qkv_proj` (rows `q`, `k`, `v`) and `gate_up_proj` (rows
    `gate`, then `up`) stay fused in llama.cpp's GGUF files (`attn_qkv`, and `ffn_up` with twice the
    rows; the `phi3` architecture has no `ffn_gate`), so both sources map them to one param each,
    used by one `nn.linear` whose output a `core.split` on the last dim cuts into the parts
    (graph-ir.md §3.4.3): no transform, and quantized weights stay quantized. (The split could also
    be §10.4's dim-0 `split` views, three params from one tensor; one matmul per fused weight is
    the transformers computation and needs no view.)
  - *Partial rotary.* `rotary_dim` is the GGUF key `${arch}.rope.dimension_count` (the converter
    writes `int(partial_rotary_factor · hidden) / heads`) and, for HF, a `default` expression
    `int(head_dim * partial_rotary)` with `partial_rotary` from `rope_parameters.partial_rotary_factor`
    or the older top-level `partial_rotary_factor` (default 1.0, transformers'
    `int(head_dim * partial_rotary_factor)`); the rope nodes set `"rotary_dim": "${rotary_dim}"`,
    and a check keeps it even and in `2 … head_dim` (graph-ir.md §3.4.1). Phi-3-mini has 96 of 96,
    the tiny `phi3_fused` 48 of 64.
  - *Long-context RoPE is rejected by `checks` (§8.5),* not by code (#129 D7, ADR-0016): the
    hyperparameter `rope_type` reads `rope_parameters.rope_type`, `rope_scaling.rope_type` and
    `rope_scaling.type` (in that order, default `default`), and the check `rope_type == 'default'`
    fails with a message that names the type (`longrope`, or `su` in older configs), so the load is
    `check_failed` (`UnsupportedModel`). Every type other than `default` is rejected, not only the
    long-context ones (owner decision on PR 249). llama.cpp's converter at the D4 commit writes long-context
    RoPE (`longrope`, `su`, also `yarn`) as the tensors `rope_factors_long.weight` and
    `rope_factors_short.weight` (`F32`, `[rotary_dim / 2]`) and the key
    `${arch}.rope.scaling.attn_factor`, and no scaling type: the GGUF check is
    `!has_tensor('rope_factors_long.weight') && !has_tensor('rope_factors_short.weight')` with a
    message that names `longrope`. These checks come first, so the message is the scaling type's
    even where a later check would also fail.
  - *Sliding window.* transformers applies `config.json`'s `sliding_window` to every Phi-3 layer
    (Phi-3-mini-4k: 2047), so the HF window is read as in Mistral's item (null or absent: full
    attention), with the same two attention variants. llama.cpp at the D4 commit reads
    `${arch}.attention.sliding_window` but disables it for `phi3` ("Phi SWA is currently
    disabled"), so GGUF files load as full attention, as llama.cpp loads them, like Mistral's
    GGUF files (owner decision on PR 249). So the HF and GGUF files of one model can differ beyond
    the window length (2047 positions for Phi-3-mini-4k), each following its own reference
    implementation. The tiny `phi3_fused` has no window, so the window path is tested end to end
    only through `mistral_swa`'s HF files (testing-strategy.md §3.13).
  - *The padded vocabulary* (Phi-3's 32,011 tokens in 32,064 rows; the tiny model's 523 in 576):
    `vocab` is the embedding's rows, and the logits have them all (§11.2: `V ≥
    @tokenizer.vocab_size`). RoPE style `rotate_half` from both sources (the first item).
  - *Tied output projections* are supported as in `llama.polyp` (`tied`, the templated `head`
    param), though no Phi-3 model is tied and the path is untested for this family (owner
    decision on PR 249).

## 10. `weights`

`weights` maps each graph name to its weight map. A graph that declares params must have an entry
(`missing_field`); a name that isn't a graph is `unknown_graph`.

```jsonc
{ "rules": [ /* rules, §10.1 */ ], "ignore": { "gguf": [ /* patterns */ ], "hf": [ /* patterns */ ] } }
```

### 10.1 Rules

| Field | Type | Required | Meaning |
|---|---|---|---|
| `param` | template string | yes | Graph param name; may contain `{i}` once (§10.2) |
| `gguf`, `hf` | template string | at least one | The tensor's name in that source; `{i}` and `i` as in §9.5 |
| `gguf_transform`, `hf_transform` | array of transforms (§10.3) | no | Applied in order when loading from that source. A `<source>_transform` without the source's name is `invalid_value` |
| `when` | bare expression (`bool`) | no | The rule exists only if true; may use `i` |

### 10.2 Which params a rule maps

The weight map of a graph is resolved against the **instantiated** graph (§9.4):

- A rule whose `param` has no `{i}` maps the declared param with exactly that name (after
  substitution).
- A rule whose `param` has `{i}` is a pattern `prefix{i}suffix`: it maps every declared param whose
  name is `prefix`, then a decimal integer without leading zeros (`0`, `1`, … ≤ 65,535), then
  `suffix`; that integer is `i` for the rule's other fields. `prefix` and `suffix` may not contain
  `${…}` that uses `i`.
- `when` is evaluated per mapped param (with its `i`); a false `when` drops the rule for that
  param.
- A rule (with a true `when` for at least one `i`, or without `when`) that maps no declared param
  is `unmatched_rule` (a typo, or a param removed by `when` without the same condition on its
  rule). Two rules that map the same param are `ambiguous_param`, naming both.

### 10.3 Transforms

A transform is an object with `kind` and its fields; numbers may be whole-string expressions. They
run in order on the source tensor; shapes are in graph order (row-major, the last dim contiguous).
Each transform's input shape must satisfy its conditions, checked from the header before any data
is read (`invalid_transform`, naming the rule, the transform and the shapes).

| `kind` | Fields | Result | Conditions |
|---|---|---|---|
| `split` | `dim: int`, `sizes: int[]`, `index: int` | Part `index` of the tensor split along `dim` into consecutive parts of the given sizes (`torch.split(t, sizes, dim)[index]`): elements `[Σ sizes[0..index], + sizes[index])` of `dim` | `0 ≤ dim < rank`; 1–64 sizes, each ≥ 1, summing to the dim's size; `0 ≤ index < len(sizes)` |
| `reshape` | `shape: int[]` | The same elements in row-major order with a new shape (`torch.reshape`) | Rank 1–6, every entry ≥ 1, same element count |
| `transpose` | — | The matrix transposed (`t.T`) | Rank 2 |
| `permute` | `dims: int[]` | `torch.permute(t, dims)` | `dims` is a permutation of `0 … rank − 1` |
| `scale` | `factor: float` | `x · fl32(factor)` per element, in `f32` (one rounding) | `factor` finite and non-zero |
| `add` | `value: float` | `x + fl32(value)` per element, in `f32` (one rounding): Gemma's `1 + w`, computed as transformers computes it (`1.0 + w.float()`) | `value` finite |

`fl32` rounds to nearest, ties to even. Transforms that would only rename, cast or combine tensors
are not in v1 (§15): the runtime casts every float param once to the compute dtype
(runtime.md §2), and no M3 model needs a tensor built from several file tensors.

### 10.4 Quantized tensors: views and host transforms

Transforms fall into two classes:

- **Views** move no data: `split` along dim 0 of a tensor of rank ≥ 2, `split` along dim 0 of a
  float rank-1 tensor, and `reshape` that keeps the last dim (or of a float tensor). A view changes
  only the shape and the byte range: rows (or elements) along dim 0 are contiguous, and a quantized
  tensor's blocks lie inside its rows, so the selected rows of a quantized tensor are a contiguous
  range of whole blocks (quantization.md §2).
- **Host transforms** are every other transform. They need the values.

The **leading views** of a rule's transform list (every transform before the first host transform)
are folded into the resolved entry's shape and byte range (§10.7): the tensor stays in its storage
dtype, and a quantized one **stays quantized**. The rest of the list, from the first host
transform on (later views included), is the entry's **host transform**: the runtime dequantizes or
widens the tensor to `f32`, runs the host transform on the host and then casts once
(runtime.md §2 step 5). A quantized tensor with a host transform is therefore dequantized when
loading, which costs memory: the load emits a `dequantized_weight` warning naming the tensor and
the extra bytes, and the runtime logs it.

So Phi-3's fused `attn_qkv` and `ffn_up` can be split into `q`, `k`, `v` and `gate`, `up` with dim-0
`split`s without dequantizing, and Gemma's `add` on its (small, float) norm weights costs nothing.

### 10.5 `ignore`

`ignore` maps a source kind to patterns of tensor names that the definition knows and doesn't use
(older transformers checkpoints carry `…rotary_emb.inv_freq`, which the op recomputes). A pattern is
1–256 bytes; `*` matches any sequence of characters (also empty, also `.`), every other character
matches itself, and at most 8 `*` are allowed (`invalid_value`). Patterns are plain strings, not
template strings. After resolving (§10.6), every
tensor of the source that no rule maps and no pattern matches is an `unmapped_tensor` **warning**
(logged at `warn` with the tensor names, at most 20 named, then a count; and reported by
`polyp validate`), never an error: unmapped tensors are not loaded (runtime.md §2).

### 10.6 Resolution and load-time checks

For the graph(s) the pipeline uses (§11), with the model source, in this order; the first failing
step stops (except that `polyp validate` reports every failure of a step):

1. **Rules:** evaluate `when` and map every rule to params (§10.2): `unmatched_rule`,
   `ambiguous_param`.
2. **Every declared param is mapped** by exactly one rule: an unmapped param is `unmapped_param`
   naming it. A mapped param whose rule has no name for the model's source is
   `missing_source_rule`.
3. **Tensors exist:** substitute the source name; a name the source lacks is `missing_tensor`,
   naming the param, the tensor and the file. Several params may map to the same tensor (each is
   loaded separately).
4. **Storage dtype:** the tensor's dtype must be one the runtime loads (runtime.md §2 step 2: `F32`,
   `F16`, `BF16`, a native quantized format or a fallback type), else `unsupported_weight_dtype`
   naming the tensor and its type. Non-float tensors are the same error.
5. **Transforms:** apply each transform's shape rule (§10.3) to the stored shape:
   `invalid_transform`. A host transform on a quantized tensor is noted for the
   `dequantized_weight` warning.
6. **Shape:** the shape after the transforms must equal the declared param shape exactly:
   `weight_shape_mismatch`, naming the param, the tensor, both shapes and the transforms. A tensor
   that stays quantized must have a last dim that is a multiple of its block size, checked again
   by the runtime (runtime.md §2 step 3).
7. **Unmapped tensors:** the warnings of §10.5.

All of this uses header metadata only: no tensor data is read.

### 10.7 The resolved weight map

The result, per graph, is the **resolved weight map** of runtime.md §2: one entry per declared param,
in declaration order, with

| Field | Meaning |
|---|---|
| `param` | The graph param name |
| `file` | The file holding the tensor (a GGUF file, or one safetensors shard) |
| `tensor` | The tensor's name in the file |
| `storage_dtype` | The tensor's storage dtype (graph-ir.md §2.2) |
| `shape` | The shape after the leading views, in graph order |
| `byte_range` | The bytes of the tensor's data after the leading views, `[begin, end)` in the file |
| `host_transform` | The remaining transforms (§10.4), possibly empty |

The runtime treats it as it treats any weight source (strict param names, storage dtype, shape,
sizes, the device's largest buffer; runtime.md §2 steps 1–6); a non-empty `host_transform` is the
"host transform" of runtime.md §2, which `polypous-polyp` implements as a pure function on `f32`
host values and the runtime calls.

## 11. `pipeline`

### 11.1 Fields

| Field | Type | Required | Meaning |
|---|---|---|---|
| `task` | `"text-generation"` \| `"graph"` | yes | The task ([pipelines.md](pipelines.md)); any other value is `unknown_task` |
| `graph` | graph name | yes | The graph the task runs (`unknown_graph`) |
| `io` | object | `text-generation` | §11.2 |
| `context` | object | `text-generation` | §11.2 |
| `components` | object: role → component | `text-generation` | §11.2. Unknown roles are `unknown_component` |
| `defaults` | object | no | Request defaults, §11.2 |

Values in `io`, `context`, `components` and `defaults` are JSON values of their field's type; the
strings among them are template strings (§5.1), evaluated after the hyperparameters, so a number
may also be written as a whole-string expression (`"${min(max_ctx, 4096)}"`). The exceptions are
the `template` of an `inline` chat template and of a `from_model` chat template's `fallback`
(pipelines.md §2.4), which are Jinja text, the token texts of the tokenizer component
(pipelines.md §2.3.6) and its `pre_tokenizers` patterns (pipelines.md §2.3.8), in which `$` is a
regex anchor; they are taken verbatim. The task `graph`
has no other fields: the model is used through `Model::run` (public-api.md §1.3).

A component is an object with `kind` (a component kind of the role, [pipelines.md §2](pipelines.md#2-task-text-generation);
an unknown kind is `unknown_component`) and the kind's fields (a wrong field or value is
`invalid_component`). Every role of the task must be present (`missing_field`).

### 11.2 `text-generation`

**`io`** names the graph's interface:

| Field | Meaning |
|---|---|
| `tokens` | Graph input of token ids: dtype `i64` or `i32`, shape `[b, s]`, where `b` is the literal `1` or a symbol and `s` a symbol |
| `past` | Graph input: dtype `i64` or `i32`, shape `[1]`: the number of positions already in the KV caches |
| `logits` | Graph output: an `F` dtype, shape `[b, 1, V]` (the last position) or `[b, s, V]` (every position; the pipeline reads the last), `V` a literal ≥ `@tokenizer.vocab_size` |

**`context`**:

| Field | Type | Meaning |
|---|---|---|
| `dim` | string | The dim symbol of the KV cache's context length (`ctx` in §2). It must appear in a state shape |
| `limit` | `int` ≥ 1 | The largest context a session may use (the model's trained context, for example `${max_ctx}`) |
| `default` | `int`, 1 … `limit` | The context of a session that doesn't choose one (public-api.md §1.5, `TextSessionOptions.max_context`) |

**Graph contract**, checked after instantiation (`pipeline_graph_mismatch`, naming the input,
output or state entry): the graph has exactly the two inputs `io.tokens` and `io.past`, the output
`io.logits`, and at least one state entry; every state entry is a KV cache entry (graph-ir.md
§2.5); every symbol of a state shape is `context.dim` or the `b` symbol of `io.tokens`; and every KV
cache entry's dtype is `@load.kv_cache_dtype` (the template writes `"dtype": "${@load.kv_cache_dtype}"`),
so the load option always takes effect. A session binds `b` to `1` and `context.dim` to its
`max_context` (runtime.md §7.1).

**`components`**: the roles `tokenizer`, `chat_template` and `sampler`, with the kinds and fields of
[pipelines.md §2.3–§2.5](pipelines.md#23-tokenizer).

The **tokenizer component** of kind `auto` or `gguf` may carry the family's token lists
([pipelines.md §2.3.6](pipelines.md#236-token-lists-of-the-definition)): `eog_tokens` (texts of
end-of-generation tokens), `fim_tokens` (the FIM groups `pre`, `suf`, `mid`, `pad`, `rep`, `sep`,
each a list of texts), `strip_after_special` (`{"except": [texts]}`), and `add_bos` and `add_eos`
(bools, [pipelines.md §2.3.7](pipelines.md#237-bos-and-eos-defaults-of-the-definition), used when
the file lacks `tokenizer.ggml.add_bos_token` / `add_eos_token`), and `pre_tokenizers` (a byte-level
BPE (`gpt2`) file's `tokenizer.ggml.pre` value → `{"pattern", "ignore_merges", "add_bos"}`,
[pipelines.md §2.3.8](pipelines.md#238-pre-tokenizer-patterns-of-the-definition)). The patterns are
compiled when the definition is validated: one outside the language of pipelines.md §2.3.9, or over
its compile limits, is `invalid_component` naming the entry. They hold the per-family
knowledge that llama.cpp compiles in, as data, so a new family needs no Polypous change; the model
file's metadata stays the primary source. Their limits (§3.3) are checked when the definition is
validated, without a model; an empty text, a `fim_tokens` group other than those six, or a list on
kind `hf_json` is `invalid_component`.

The **chat template component** has no built-in templates: `from_model`'s `fallback` is the
family's own Jinja text (`{"template": …}` or null) and `inline` is Jinja text
([pipelines.md §2.4](pipelines.md#24-chat-template)). Both are compiled when the definition is
validated, without a model; one that doesn't compile is `invalid_component`. This replaces the
earlier check of built-in names.

**`defaults`**: optional request defaults, each with the type and range of the request field of the
same name ([pipelines.md §2.1](pipelines.md#21-requests)): `max_tokens`, `temperature`, `top_k`,
`top_p`, `min_p`, `repeat_penalty`, `repeat_last_n`. A request field that is absent takes the
`.polyp` default, then the built-in default of pipelines.md §2.1. A value out of range is
`invalid_value`, for example a `temperature` above `0` and below `1e-6` (it must be exactly `0` or
in `[1e-6, 100]`).

**Values of the built-in definitions** (#150; owner decision on PR 232): `llama.polyp` and
`mistral.polyp` (and `phi3.polyp`, #154) set no `defaults`, so requests take the built-in defaults of pipelines.md §2.1,
which are llama.cpp's (llama.cpp has no per-model sampling defaults; the `defaults` of §2 equal
two of them and are only an example). Their `context` is `limit` `${max_ctx}` and `default`
`${min(max_ctx, 4096)}`.

**The context of the M3 exit check** (owner decision D3) is not a `.polyp` default: the exit check
creates its session with `max_context: 512` (`polyp generate --max-context 512`). `llama.polyp`
keeps `min(max_ctx, 4096)`; on a device where that session doesn't fit, session creation fails with
`OutOfMemory` before anything is allocated (runtime.md §7.1) and the app chooses a smaller context.

## 12. Loading a model with a definition

`Engine::load` (public-api.md §1.5) and `polyp validate --weights` (§13, without steps 9–10) run, in
this order, stopping at the first error:

1. **Open the source** (§6): the GGUF header, or `config.json`, the safetensors headers and the
   tokenizer files' sizes. Only headers and metadata are read.
2. **Choose the definition** (§7.2).
3. **Hyperparameters** (§8.1–§8.4), then **checks** (§8.5).
4. **Instantiate** the pipeline's graph (§9.4) with the load's compute dtype. (`polyp validate`
   instantiates every graph of the file.)
5. **Pipeline:** the graph contract and the context values (§11.2).
6. **Components:** build the tokenizer (with the tokenizer component's token lists for a `gguf`
   tokenizer), read the EOG ids, compile the chat template, configure the sampler
   ([pipelines.md §2](pipelines.md#2-task-text-generation)).
7. **Resolve the weight map** (§10.6).
8. **Plan** the graph for the device (runtime.md §1).
9. **Load the weights** from the resolved map (runtime.md §2).
10. The model is ready.

## 13. Distribution

- Official definitions live in `polyps/` (one file per family, for example `polyps/llama.polyp`)
  and are compiled into the binary (§7.3). Each is also usable as a standalone file.
- Apps register more files or directories at runtime (§7.3).
- **`polyp validate <file.polyp> [--weights <model>] [--json]`** checks a definition
  (public-api.md §1.5, "CLI"):
  - without `--weights`: the file (§3), the header (§4), every expression and template string
    statically (syntax, names, types, cycles; §5, §8), `match`, the structure of the graph
    templates, the weight rules and the pipeline section. Nothing needs a model.
  - with `--weights <model>` (a GGUF file or an HF directory): additionally §12 steps 1 (with the
    model), 3–7 for every graph of the definition, without a device: hyperparameters, checks,
    instantiation and Graph IR validation, the pipeline contract, the tokenizer and chat template,
    and the full weight map with storage dtypes, shapes and byte sizes. No tensor data is read and
    nothing is computed: this is owner decision D2's "the 8B F16 checkpoint loads". If the
    definition's `match` doesn't select the model, a `not_matched` warning says so; the check runs
    anyway.

## 14. Security model

`.polyp` files and model files may come from untrusted sources. Because they are data only, the
worst case must be a **load error**, never code execution or unbounded resource use:
- Every limit of this spec, of the Graph IR (graph-ir.md §4.3) and of the readers (formats.md) is
  enforced before allocating memory proportional to untrusted values (§3.3).
- Expressions are total and bounded (§5.7); there is no way to name a file, run a program or reach
  the network from a definition. `homepage` is never fetched.
- Chat templates from model files are rendered in minijinja's sandbox, without filesystem or
  template loading, with fuel and recursion limits ([pipelines.md §2.4](pipelines.md#24-chat-template)).
- Model weight files that can contain code (pickles) are never read (§6.2).
- No panic on any input: the crate returns diagnostics. Third-party code it calls with untrusted
  data (the `tokenizers` crate, minijinja) is wrapped so that a panic becomes an error
  (`unsupported_tokenizer`, `chat_template_error`) and never crosses the API (public-api.md §2
  rule 8).

## 15. Not in v1

- **JSONC** (`//` comments, trailing commas): no. `_comment` fields serve hand-authoring, and plain
  JSON keeps every JSON tool and the schema (§3.5) working. Adding it later is backward compatible.
- **`imports`** (cross-file reuse, for example of CLIP or T5 encoders): no. Definitions copy what
  they share; a later format version may add imports with their own resolution and security rules.
- Transforms `concat` (a param from several tensors), `cast` and `rope_permute`: no M3 model needs
  them (RoPE style is chosen per source, §9.6). They can be added to the catalog later.
- Source kinds beyond `gguf` and `hf`: a bare safetensors file with embedded metadata, split GGUF
  files, ONNX.
- Array literals in expressions (an array value comes from model metadata or a literal `default`,
  §5.3, §8.1) and per-iteration attributes in a `repeat` body (graph-ir.md §3.5).
- Tasks other than `text-generation` and `graph` (ASR in M5, image generation in M6).
