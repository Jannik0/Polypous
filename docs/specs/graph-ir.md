# Spec: Graph IR

**Status:** Binding for M1: §2 (all), §3.1–§3.3 (general rules and the M1 op catalog), §4, §5 and §6.
Binding for M2 (training): initial values and `trainable` (§2.4, §2.4.1), training mode (§3.1.10),
gradients (§3.1.11), random values (§3.1.12), the training mode of `nn.batch_norm` and `nn.dropout`
(§3.3) and `invalid_init` (§4.2). Binding for M3 (pretrained LLMs): quantized params (§2.2), state
in sessions and KV caches (§2.5), the dtype exception of KV caches (§3.1.2), the numerics of §3.1.8,
inference-only ops (§3.1.11), quantized weights of `nn.linear` and `nn.embedding` (§3.3), the
`transformer` opset (§3.4) and the codes and runtime errors it adds (§4.2, §4.4). Draft: §3.5
(planned ops) and §7. **Crate:** `polypous-ir`

The Graph IR is Polypous' serializable description of a neural network. Visual builders write it,
`.polyp` files generate it, the trainer trains it, and the runtime executes it. It is **pure data**
with no dependency on Burn.

## 1. Design goals

1. **Editable by tools.** Stable node ids, opaque `meta` that is preserved for UI data (positions,
   colors, comments), and validation errors that point at a node.
2. **Big models stay compact.** `repeat` blocks describe N identical layers once.
3. **State is explicit.** Values that persist between calls (KV cache, recurrent state) are
   declared, not hidden in ops.
4. **Versioned.** Every graph declares its format version and the opset versions it uses. Older
   graphs are migrated forward when loaded.
5. **Checked before running.** Dtypes and (symbolic) shapes are inferred and checked when the graph
   is built, before any computation.

## 2. Document structure (JSON)

```json
{
  "format": "polypous.graph",
  "format_version": 1,
  "opsets": { "core": 1, "nn": 1 },
  "name": "mnist-mlp",
  "meta": { "builder": { "canvas": { "zoom": 1.0 } } },

  "dims": { "batch": { "min": 1 } },

  "inputs":  [ { "name": "image", "dtype": "float", "shape": ["batch", 784] } ],
  "outputs": [ { "name": "logits", "value": "fc2" } ],

  "params": [
    { "name": "fc1.weight", "dtype": "float", "shape": [128, 784], "init": { "kind": "kaiming_uniform" } },
    { "name": "fc1.bias",   "dtype": "float", "shape": [128],      "init": { "kind": "zeros" } },
    { "name": "fc2.weight", "dtype": "float", "shape": [10, 128],  "init": { "kind": "kaiming_uniform" } },
    { "name": "fc2.bias",   "dtype": "float", "shape": [10],       "init": { "kind": "zeros" } }
  ],

  "nodes": [
    { "id": "fc1",  "op": "nn.linear", "inputs": { "x": "image" },
      "params": { "weight": "fc1.weight", "bias": "fc1.bias" } },
    { "id": "act1", "op": "nn.relu",   "inputs": { "x": "fc1" } },
    { "id": "fc2",  "op": "nn.linear", "inputs": { "x": "act1" },
      "params": { "weight": "fc2.weight", "bias": "fc2.bias" },
      "meta": { "builder": { "x": 420, "y": 80 } } }
  ]
}
```

### 2.1 Nodes, values and references

A node is a JSON object with these fields:

| Field | Required | Content |
|---|---|---|
| `id` | yes | The node's name in the value namespace |
| `op` | yes | Full op name, `opset.op_name` (`nn.linear`), or `repeat` (§2.6) |
| `inputs` | if the op has inputs | Op input name → value reference. A variadic input (only `core.concat` in M1) takes a JSON array of references |
| `params` | if the op has params | Op param name → graph param name |
| `attrs` | if the op has attributes | Attribute name → value (§3.1.7) |
| `meta` | no | Opaque (§2.8) |

Optional inputs, params and attrs may be left out. A name the op doesn't define is an error.

- Graph inputs, state entries and node outputs share **one namespace of values**.
- Every op output is a named **port**. An op with one output has the single port `out`. A reference
  is either `"node_id:port"` or a bare `"node_id"`, which means `"node_id:out"`. A bare id of a
  node that has no `out` port (a multi-output op) is an error. Graph inputs and state entries are
  referred to by their name only. Port names of multi-output ops are listed in the op tables (§3).
- Parameter names are separate from value names and may contain dots (`layers.3.attn.q.weight`).
- **Names.** Node ids, graph input, output and state names: 1–128 bytes of ASCII letters, digits,
  `_`, `-` and `.`, never `:`. Parameter names: 1–256 bytes of the same characters. `{i}` may
  appear only in `params_prefix` and `state_prefix` (§2.6), which are up to 256 bytes of these
  characters and `{i}`; body param references themselves are plain parameter names. Dim symbols:
  see §2.3.
- `outputs` entries are `{ "name": …, "value": <reference> }`. Output names are their own
  namespace and must be unique.

### 2.2 Dtypes

| Dtype | Meaning |
|---|---|
| `f32`, `f16`, `bf16` | Float tensors |
| `i64`, `i32` | Integer tensors (token ids, indices) |
| `bool` | Masks |
| `float` | On params: "any float or quantized storage". The actual storage dtype comes from the weight file (`f16`, `q4_k`, …), and ops see the param in the **compute dtype**. On graph inputs, state entries and some `dtype` attributes: the compute dtype itself (see below) |

Value tensors have **rank 1 to 6**. There is no rank 0: a scalar is a tensor of shape `[1]` (§3.1.5).

**Compute dtype.** Each loaded model has a compute dtype: `f32` by default, `f16` or `bf16` where
the device supports them. The runtime casts every `float` param to it when it loads the param.
Validation takes the compute dtype as an input (default `f32`) and types every `float` param with
it.

**`float` as a value dtype.** Graph inputs and state entries declare their dtype. Besides the
concrete dtypes they may declare `"float"`, which means the compute dtype. So may the `dtype`
attribute of `core.cast`, `core.constant`, `core.zeros`, `core.ones`, `core.full`,
`core.full_like` and `core.arange`. With it, one graph is valid for every compute dtype:
- Validation resolves every `"float"` to the compute dtype it is given, before dtype inference.
  The strict rule of §3.1.2 is unchanged: a `float` input has exactly the compute dtype. A graph
  whose inputs declare a concrete `f32` still validates only with compute dtype `f32`, unless it
  casts.
- `"float"` is not allowed anywhere else. In particular, index dtypes (`dtype` of `core.argmax`,
  `core.argmin`, `core.top_k`) must be `I`. Elsewhere it is `invalid_attr` (attributes) or
  `invalid_value` (other fields).
- Scalar values of `core.constant`, `core.full` and `core.full_like` with dtype `float` are rounded
  to the compute dtype.
- The runtime checks given input and state values against the resolved dtype (`InvalidInput` on a
  mismatch, §2.3.4).
- Saving keeps `"float"` as written; it is never replaced by the resolved dtype.

**Device support.** Not every device supports every dtype. On Vulkan, for example, `bf16` depends on
device extensions (Mesa lavapipe has none), and `i64` on `shaderInt64`. The backend reports support
per device, and per op where an op lacks an implementation for a dtype on a backend. The rule:

- The graph is valid independently of any device. Device support is checked by the runtime.
- When a graph is prepared for a device, and at the latest before the first node of a call runs,
  the runtime checks every value dtype and every (op, dtype) pair of the graph against the device,
  and the compute dtype against the device.
- A failure is a `polypous::Error` with kind `UnsupportedOperation`
  ([public-api.md §2](public-api.md#2-wrapper-friendliness-rules-binding-for-all-public-items), rule 7).
  Its context names the node, op, dtype and device. Nothing has run on the device yet.
- The runtime never converts a dtype silently. It casts only where the graph has `core.cast` or
  where the compute dtype rule above applies.

**Quantized storage dtypes (M3).** Quantized formats are **storage dtypes of parameters, not value
dtypes**: no graph input, state entry, node output or `dtype` attribute can have one, and a graph
never names one. A `float` param may be stored in a weight file as `f32`, `f16`, `bf16` or a
quantized format ([quantization.md §1](quantization.md#1-scope)): the native formats `q8_0`, `q4_k`,
`q5_k` and `q6_k` (GGUF's `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, quantized along the last dim), and the
other GGUF types that are dequantized when loading. The rules:
- **Validation is unchanged.** It doesn't know the storage dtype (that comes from the weight file)
  and types every `float` param with the compute dtype, quantized or not. A graph is valid or
  invalid independently of its weights.
- **Where a quantized param stays quantized.** Only the `weight` of `nn.linear` and of
  `nn.embedding` (§3.3) runs on the quantized blocks: the runtime computes `nn.linear` with
  `qmatvec` or `qmatmul`, chosen by the activation row count, and `nn.embedding` with `qget_rows`
  ([quantization.md §4](quantization.md#4-operations-on-quantized-tensors)). The result is the op's
  result with the weight dequantized exactly (the format's formula in `f32`) and then used as the
  compute-dtype param would be, within the tolerance of quantization.md §6.
- **Every other use** (another op, another role, or `bias`), and a param with a host transform of
  the `.polyp` weight map, sees the param dequantized to the compute dtype when the model is
  loaded, once, as [runtime.md §2](runtime.md#2-weights) says. If a
  param has such a use, every use sees that dequantized tensor; the quantized blocks are not kept.
- **Tied params** (one param used by `nn.embedding` and `nn.linear`, Llama-3.2's tied output
  projection) stay quantized for both uses; the blocks are loaded once.
- A quantized param's last dim (the row length: `in` of `nn.linear`, `dim` of `nn.embedding`) must
  be a multiple of the format's block size (32 for `q8_0`, 256 for the `_k` formats). That is a
  property of the weight file, checked when loading (runtime.md §2).

### 2.3 Shapes and symbolic dims

A shape is a list of 1–6 dimensions. Each dimension is:

- an integer literal ≥ 1 (`784`)
- a **symbol** declared in `dims` (`"batch"`, `"seq"`), which binds to a value on each call. A
  symbol may declare `min` (default 1, must be ≥ 1) and `max` (≥ `min`, no default).
- a **dim expression** over symbols (`"past + seq"`), §2.3.1.

Where dims may appear:

| Place | Allowed |
|---|---|
| Graph input shapes | Literals and plain symbols. This is where symbols get bound |
| State shapes | Literals, symbols and expressions |
| Param shapes | Literals only |
| Dim attributes of ops (`reshape`, `slice`, `pad`, `full`, …) | Literals and expressions (§3.1.7) |
| Inferred shapes | Anything shape inference produces |

Every symbol used anywhere must appear as a plain symbol in some graph input or state shape, so
that the runtime can bind it. Symbols declared in `dims` but never used are allowed.

**Zero-size dims are not allowed in M1.** Every literal is ≥ 1, every symbol binds to ≥ 1, and every
inferred dim must evaluate to ≥ 1. PyTorch allows empty tensors, but Burn 0.22.1's support for them
across backends is unverified and M1 models don't need them. Relaxing this later is backward
compatible.

#### 2.3.1 Grammar

Dim expressions are JSON strings. Whitespace between tokens is ignored.

```
expr   = term   { ("+" | "-") term }
term   = factor { ("*" | "//" | "%") factor }
factor = INT | SYMBOL | "(" expr ")" | ("min" | "max") "(" expr "," expr ")"
INT    = digit { digit }                       (decimal, fits in i64)
SYMBOL = (letter | "_") { letter | digit | "_" }   (1–64 bytes, declared in `dims`, not `min`/`max`)
```

- `+ - *` are integer arithmetic. `//` is **floor** division and `%` the matching remainder
  (`a % k = a - k * (a // k)`, always in `[0, k)`), as in Python.
- The right operand of `//` and `%` must normalize to an integer literal ≥ 1. Division by a symbol
  is not allowed.
- There is no unary minus.

Why these operators: `+` and `-` for concatenated or sliced dims (`past + seq`), `*` for
`flatten`/`reshape` (`batch * seq`), `//` for conv/pool output sizes
(`(H + 2*p - d*(k - 1) - 1) // s + 1`) and `split` sizes, `%` for completeness of `//`, and
`min`/`max` for `slice`, where PyTorch clamps the bounds to the dim size. Divisors are literals
because conv/pool strides are literal attributes, and a literal divisor keeps the normal form simple.

#### 2.3.2 Normal form

Every dim normalizes to a **sum of terms** `c * m`: an integer coefficient `c ≠ 0` times a
monomial `m`, which is a product of zero or more **atoms** (a monomial with no atoms is the
constant term). An atom is a symbol or an opaque term `(e) // k`, `min(e1, e2)` or `max(e1, e2)`
whose arguments are themselves in normal form. Normalization works bottom-up:

1. `+`, `-`, `*`: expand products, collect equal monomials, drop zero coefficients. Literal-only
   subexpressions fold to a literal.
2. `e // k`: if `e` is a literal, fold it. If `k = 1`, the result is `e`. Otherwise split every
   coefficient (and the constant) of `e` as `c = k*q + r` with `0 ≤ r < k`. Then
   `e // k = Q + (R // k)`, where `Q` collects the `q` parts and `R` the `r` parts. `R // k` folds
   if `R` is a literal and is otherwise an opaque atom. So `(2*seq + 1) // 2 = seq`.
3. `e % k` normalizes as `e - k * (e // k)`.
4. `min(a, b)`, `max(a, b)`: if `a - b` normalizes to a literal, pick the smaller or larger
   argument. Otherwise it is an opaque atom whose two arguments are sorted by their canonical string.

**Canonical order and string.** Atoms in a monomial are sorted by their canonical string (symbols
by name, byte order). Terms are sorted by degree (descending), then by monomial string (the atoms'
strings joined with `*`, without the coefficient), with the constant last.
The canonical string uses the grammar's syntax: `past + 2*seq - 1`, `(H + 1) // 2`,
`min(10, seq)`. It parses back to the same normal form. Error messages and inferred shapes print it.
- Coefficients `±1` are not written; other coefficients are written as `c*m`.
- An opaque `//` atom is written in parentheses when it is multiplied by a coefficient or another
  atom (`2*((H + 1) // 2)`), because `*` and `//` bind equally and associate to the left. Its
  dividend is written in parentheses unless it is a single symbol or `min`/`max` (`H // 2`).
- There is no unary minus, so a normal form whose first term is negative starts with `0 - `
  (`0 - seq + 1` for `1 - seq`). The zero dim is `0`. A coefficient of `i64::MIN` is `dim_overflow`,
  so every coefficient's absolute value is an `i64` and the string parses back.

#### 2.3.3 Equality

Two dims are **equal** when their normal forms are identical. This is sound but not complete:
`(seq // 2) * 2` and `seq` are not provably equal even when `seq` is always even. Wherever an op
requires equal dims (broadcasting, `concat`, `matmul`, param shapes, `reshape` element counts,
`repeat` carries, state updates), "not provably equal" is a validation error on that node. Graphs
fix this with an explicit `reshape` or by using the same expression.

#### 2.3.4 What validation proves and what the runtime checks

Validation proves:
- every node's output dtype and shape (as normal forms), and the equalities each op requires
- every literal or literal-folded dim is ≥ 1, and every literal bound (`top_k` `k`, `slice`
  bounds) is in range when both sides are literals
- every used symbol can be bound (§2.3)

On each call, before any node runs, the runtime:
1. Checks every graph input and state value: present, declared dtype (`float` resolved to the
   compute dtype, §2.2), declared rank.
2. Binds symbols: a plain-symbol dim of an input or state value (inputs in declaration order, then
   state, dims left to right) binds the symbol on its first occurrence. Every later occurrence must
   have the same value. Literal dims must match exactly. State means every root-level entry after
   expanding repeats: root state in declaration order, then body state depth-first in node order,
   iteration by iteration (`layers.0.k`, `layers.0.v`, `layers.1.k`, …).
3. Checks every bound value against the symbol's declared `min`/`max`.
4. Evaluates the expression dims of state shapes and compares them with the given state values.
5. Evaluates every inferred dim and every dim attribute of every node with checked `i64`
   arithmetic. Each shape dim must be ≥ 1, each attribute must be in its range (for example
   `slice` `start ≥ 0`, `top_k` `k ≤` the dim size), and each value's element count must fit
   in `u64` and `usize`.

Any failure is an `InvalidInput` error naming the input, symbol or node, and nothing runs. After
these checks no op can fail on shapes, so backend ops only fail on values (out-of-range indices,
§3.1.8) or device errors.

#### 2.3.5 Limits

Dim expressions come from untrusted documents:
- an expression string is at most 256 bytes, and its parentheses and `min`/`max` calls nest at
  most 16 deep
- a normal form has at most 64 terms, and each monomial has degree at most 8
- literals, coefficients and all intermediate values are `i64`, with checked arithmetic. Overflow is
  the validation error `dim_overflow`, or `InvalidInput` when it happens while the runtime
  evaluates bound dims.

### 2.4 Parameters

```json
{ "name": "conv1.weight", "dtype": "float", "shape": [32, 1, 3, 3],
  "init": { "kind": "kaiming_uniform", "a": 2.2360679 }, "trainable": true }
```

- In M1, `dtype` must be `float` and `shape` must be literals (rank 1–6). Other dtypes are reserved
  (`unsupported_in_version`).
- A param may be used by several nodes (weight tying). An unused param is not an error, unless its
  `init` is fan-based (§2.4.1).
- `init` kinds (v1): `zeros`, `ones`, `constant{value}`, `uniform{low,high}`, `normal{mean,std}`,
  `xavier_uniform`, `xavier_normal`, `kaiming_uniform{a}`, `kaiming_normal`. The values each kind
  gives, and the fan-in and fan-out that the fan-based kinds take from the ops using the param, are
  in §2.4.1. Pretrained models ignore `init`: weights come from files. Validation checks `init`
  whether or not weights are loaded later; the trainer applies it to the params that get no loaded
  weights ([training.md](training.md)).
- `init` fields: `constant.value`, `uniform.low`/`high` and `normal.mean`/`std` are required,
  `kaiming_uniform.a` is optional (default as in `torch.nn.init.kaiming_uniform_`, `0`). All are
  JSON numbers and must be finite. Other fields are `unknown_field`. `init` itself is optional.
  As in `torch.nn.init`, which raises for each of these, the values must also be usable:
  `uniform.low ≤ uniform.high`, `normal.std ≥ 0`, and `constant.value`, `uniform.low`/`high` and
  `normal.mean`/`std` must round to a finite `f32`. A violation is `invalid_value` on the field.
  (`low = high` and `std = 0` are allowed and give a constant.)
- `trainable` defaults to `true`. A param with `trainable: false` gets no gradient, is never
  updated by the optimizer and has no optimizer state; it is still initialized (from `init` or a
  weight file) like every other param. A param used as `running_mean` or `running_var` of
  `nn.batch_norm` is never trained, whatever `trainable` says (§3.3). `trainable` doesn't change
  what a call computes.
- A graph without `init` is valid. A trainable param with neither `init` nor a loaded weight is an
  error when the trainer is created, listing those params (owner decision 8 for M2; the error is
  specified in [training.md](training.md)).

#### 2.4.1 Initial values

The trainer computes initial values on the host, never on the device, from the training seed (a
`u64`, [training.md](training.md)), the param's name and shape, and its `init`. Each param has its
own random stream (§3.1.12), so its values don't depend on the device, on other params or on the
order params are initialized in. Every value is computed in `f64` exactly as written below and
rounded once to `f32` (round to nearest, ties to even). Training is `f32` only in M2 (§3.1.11), so
initial values are `f32`.

Element `i` is the element at row-major index `i` of the param. With
`key = stream_key(seed, 0, "init:" + name)` (§3.1.12), `U(i)` and `N(i)` are the uniform and normal
values of §3.1.12 for that key. Integers (fans) convert to `f64` with round to nearest.

| Kind | Value of element `i` |
|---|---|
| `zeros` | `0` |
| `ones` | `1` |
| `constant{value}` | `value` |
| `uniform{low, high}` | `low + (high - low) · U(i)` |
| `normal{mean, std}` | `mean + std · N(i)` |
| `kaiming_uniform{a}` | `uniform` with `low = -bound`, `high = bound`, where `gain = sqrt(2 / (1 + a · a))`, `std = gain / sqrt(fan_in)`, `bound = sqrt(3) · std` |
| `kaiming_normal` | `normal` with `mean = 0`, `std = gain / sqrt(fan_in)`, `gain = sqrt(2 / (1 + 0))` |
| `xavier_uniform` | `uniform` with `low = -bound`, `high = bound`, where `std = 1 · sqrt(2 / (fan_in + fan_out))`, `bound = sqrt(3) · std` |
| `xavier_normal` | `normal` with `mean = 0`, `std = 1 · sqrt(2 / (fan_in + fan_out))` |

- These are the formulas of `torch.nn.init` (`kaiming_uniform_`, `kaiming_normal_`,
  `xavier_uniform_`, `xavier_normal_`) in the same order of operations. The values themselves
  differ from PyTorch's, because the random numbers come from the Polypous generator.
- `kaiming_*` use `fan_in` (PyTorch's `mode="fan_in"`) and the leaky-relu gain
  (`nonlinearity="leaky_relu"`). Neither is configurable. `kaiming_normal` has no `a`: it is
  always `0` (PyTorch's default), and a field `a` on it is `unknown_field`. Adding `a` later is
  backward compatible. `xavier_*` use gain `1`.
- `uniform` values lie in `[low, high]` after rounding. `normal` values are unbounded; with an
  extreme `mean` or `std` they may round to `±inf` (IEEE 754), as in PyTorch.

**Fans.** The fan-based kinds (`kaiming_*`, `xavier_*`) take `fan_in` and `fan_out` from the
nodes that use the param, by the param's role in the op:

| Op | Param | `fan_in` | `fan_out` |
|---|---|---|---|
| `nn.linear` | `weight` `[out, in]` | `in` | `out` |
| `nn.embedding` | `weight` `[num, dim]` | `dim` | `num` |
| `nn.conv1d` | `weight` `[C_out, C_in/groups, k]` | `C_in/groups · k` | `C_out · k` |
| `nn.conv2d` | `weight` `[C_out, C_in/groups, kh, kw]` | `C_in/groups · kh · kw` | `C_out · kh · kw` |

- This is PyTorch's `torch.nn.init._calculate_fan_in_and_fan_out`: `fan_in = shape[1] · rf`,
  `fan_out = shape[0] · rf`, where `rf` is the product of the dims after the second. `groups` is
  already in the weight shape, and `fan_out` is not divided by it, as in PyTorch.
- `nn.embedding`'s fans are PyTorch's computation for its 2-D weight. (PyTorch's `nn.Embedding`
  initializes with `normal(0, 1)`, which is the kind `normal` here.)
- Every other role has no fans: biases, the params of the normalization ops (also a
  multi-dimensional `layer_norm` weight) and `batch_norm`'s running statistics. PyTorch raises for
  tensors with fewer than 2 dims; Polypous goes further and accepts only the roles of the table.
- A fan-based kind is the validation error `invalid_init` (§4.2) on the param when:
  - no node uses the param (after expanding repeats);
  - a node uses it in a role without fans;
  - two uses give different `(fan_in, fan_out)`. With the roles of the table the fans depend only
    on the param's shape, so this can't happen in `nn` v1; the rule is there for later ops whose
    fans follow another rule.
- The kinds without fans (`zeros`, `ones`, `constant`, `uniform`, `normal`) work on every param,
  used or not.

### 2.5 State

```json
"state": [
  { "name": "k_cache", "dtype": "f16", "shape": ["batch", "n_kv_heads", "max_ctx", "head_dim"], "init": "zeros" }
]
```

A node reads state by referencing its name like any value. A node writes state through
`"state_updates": { "k_cache": "attn:k_cache_out" }` on the graph root (or inside a `repeat` body).
The runtime keeps state per **session** and places it on the device of the block that owns it.

**What M1 implements:**
- `state` entries on the graph root and in `repeat` bodies (§2.6), with a concrete value dtype
  or `float` (the compute dtype, §2.2), and `init: "zeros"` (the only init kind in M1).
- `state_updates`: each state entry is updated at most once per call (JSON object keys are unique,
  §4.2 `invalid_json`). Root `state_updates` target root state entries; a body's `state_updates`
  target the body's own state entries, by their local names. Any other target is
  `unknown_reference`. The update's dtype must equal
  the entry's dtype and its shape must be provably equal to the entry's shape. Nodes that read a
  state entry during a call see the value from the start of the call; the update takes effect for
  the next call.
- **Stateless calls (M1, unchanged).** A call without a session takes the state values as extra
  inputs, keyed by state name next to the graph inputs, and returns every state entry as an extra
  output in a separate map keyed by state name: the updated value, or the input value unchanged if
  the entry has no update. A missing state value is `InvalidInput`. The caller creates the initial
  values (zeros of the declared dtype and shape). The call contract of the interpreter is in
  [runtime.md §3](runtime.md#3-calls).

**Sessions (M3).** A **session** keeps a graph's state between calls on the plan's device
([runtime.md §7](runtime.md#7-sessions)). It allocates every state entry once, as zeros of its
declared dtype and shape, with the symbols of state shapes bound when the session is created
(`max_ctx` in the example above). A call on a session gives only the graph inputs; it reads the
session's state and, when it succeeds, leaves the updated state in the session. What a call sees is
the same as in a stateless call: nodes read the state from the start of the call, and updates take
effect for the next call.

**KV caches (M3).** A state entry that is the `k_cache` or `v_cache` input of a
`transformer.attention` node (§3.4) is a **KV cache entry**. Its dtype may differ from the compute
dtype (§3.1.2), and the node writes into it **in place**: the entry is updated by the node's port
of the same name and has no reader besides the node, so no node can observe the old value after
the write (§3.4.2, "KV cache entries"; a graph that breaks this is `invalid_kv_cache`, §4.2).
The node writes only positions `[past, past + seq)` of the cache, so positions before `past` are
the same before and after the call, whether or not the call succeeds; runtime.md §7 builds the
session's failure rules and prefix truncation on that.

### 2.6 Repeat blocks

```json
{ "id": "layers", "op": "repeat", "count": 32,
  "carry": { "h": "embed" },
  "body": {
    "params_prefix": "layers.{i}.",
    "state_prefix":  "layers.{i}.",
    "state": [ "... optional state entries, named without the prefix ..." ],
    "nodes": [ "... nodes using value 'h' and params like 'attn_norm.weight' ..." ],
    "state_updates": { "... body-local state name": "body value reference" },
    "carry_out": { "h": "ffn_residual" }
  }
}
```

- The body runs `count` times (an integer literal, 1–65,536). Value `h` is passed from one
  iteration to the next. `carry` must have at least one entry, and `carry_out` must have exactly the
  same keys. For each key, the `carry_out` value must have the same dtype as the `carry` value and a
  provably equal shape.
- `{i}` in `params_prefix` and `state_prefix` is replaced by the iteration index (`0`…`count-1`).
  A body param name `n` refers to the graph param `params_prefix(i) + n`. Without `{i}`, all
  iterations share the params. Body `state` entries become root-level state entries named
  `state_prefix(i) + n`, so `state_prefix` must contain `{i}` if the body declares state.
- Scoping: body nodes may reference the carry names, other body nodes, and every value of the
  enclosing scope (graph inputs, state, nodes of the enclosing scope that don't depend on this
  repeat). Body ids, carry names and body state names must not reuse a name of any enclosing scope
  (`duplicate_name`), so a name never shadows another. Outside the body, only
  `"<repeat id>:<carry name>"` refers to the final carried value; the repeat node has no `out` port.
- Repeats may nest (at most 8 levels). Prefixes of nested repeats concatenate, outer first.
- Validation infers a body **once**, for all iterations. So a body param must have the same shape
  in every iteration: if `params_prefix(i) + n` differs in shape between iterations, the node is
  `shape_mismatch` (naming the param and the iteration).
- Expanded names follow the naming rules: `params_prefix(i) + n` is a parameter name (≤ 256 bytes)
  and must be declared in `params` for every iteration, and `state_prefix(i) + n` is a state name
  (≤ 128 bytes) that must be unique among all root-level state names after expansion.
- Each iteration is a **placement block** by default ([placement.md](placement.md)). In M1 the
  interpreter runs on a single device, so this has no effect yet.

### 2.7 Subgraphs (functions)

Reusable bodies can be declared once under `"functions": { "name": { inputs, outputs, params, nodes } }`
and used with `{ "op": "call", "function": "name", ... }`. Builders use this for user-defined
"composite layers". There is no recursion.

**Not in M1 or M2** (owner decision 4 for M2). Functions arrive in a later milestone with the
builder's composite layers. Until then a `functions` field on the graph or a node with `op: "call"`
is the validation error `unsupported_in_version`.

### 2.8 `meta`

`meta` may appear on the graph, on nodes, params, inputs and outputs. Its content is opaque (any JSON
value). Polypous preserves it through load/save and never interprets it. The `meta.builder` namespace
is reserved for visual tools. `meta` is subject to the JSON limits of §4.3.

### 2.9 Fields

Every object of the document has exactly these fields; any other field is `unknown_field`
(outside `meta`), a missing required field is `missing_field`.

| Object | Required | Optional |
|---|---|---|
| Graph | `format`, `format_version`, `opsets`, `outputs` (at least one entry), `nodes` | `name`, `meta`, `dims`, `inputs`, `params`, `state`, `state_updates` |
| `dims` entry | — | `min`, `max` |
| Input | `name`, `dtype`, `shape` | `meta` |
| Output | `name`, `value` | `meta` |
| Param | `name`, `dtype`, `shape` | `init`, `trainable`, `meta` |
| State entry | `name`, `dtype`, `shape` | `init` (default `"zeros"`) |
| Op node | `id`, `op` | `inputs`, `params`, `attrs`, `meta` |
| `repeat` node | `id`, `op`, `count`, `carry`, `body` | `meta` |
| `repeat` body | `nodes`, `carry_out` | `params_prefix`, `state_prefix` (both default `""`), `state`, `state_updates` |

`format` and `format_version` are checked first; if either is missing or unsupported, nothing else
is checked. `functions` on the graph is `unsupported_in_version` (§2.7), not `unknown_field`.

## 3. Opsets

Ops are grouped into versioned opsets. **The tables in §3.2 and §3.3 are the M1 op catalog.** The
catalog in `polypous-ir` implements exactly these rows, and a test checks that its op names match the
first column of these tables (#39). Each M1 op is one table row whose first cell is the full op name
in backticks. §3.4 specifies the `transformer` opset of M3 in the same form. It is binding, but not
in the catalog until its implementation task adds it: until then `"transformer"` in `opsets` is
`unsupported_opset`, and the catalog test reads §3.2 and §3.3 only (it stops at §3.4's heading).
The task that adds the ops to the catalog extends the test to §3.4. Ops in §3.5 are planned.

### 3.1 General rules

These rules apply to every op unless its row or note says otherwise.

#### 3.1.1 Notation in the tables

- **Dtype classes:** `F` = `f32 f16 bf16`, `I` = `i64 i32`, `B` = `bool`, `N` = `F` or `I`,
  `A` = any dtype. `T` means "the same dtype as `x`" (or `a`). `C` is the compute dtype (§2.2).
- `x.shape = [d0, …, d(r-1)]`, `r` = rank of `x`.
- Attributes are written `name: type = default`. No default means required. `?` means optional
  with no default.
- `F.` is `torch.nn.functional.`.
- **Differentiable** "yes" means: with respect to every float input and every param. Integer and
  bool inputs are never differentiable. What the gradients are is §3.1.11.

#### 3.1.2 Dtypes (strict)

All inputs (and params) of an op that must agree have **the same dtype**. There is no implicit
promotion: `add(f16, f32)` and `linear(f32 x, f16 weight)` are `dtype_mismatch` errors. Graphs
convert with `core.cast`. Index inputs (`index`, `ids`) are an exception: they accept `i32` or
`i64` regardless of the other inputs. An input whose dtype is outside its class is
`unsupported_dtype`.

**KV cache exception (M3).** The `k_cache` and `v_cache` inputs of `transformer.attention` (§3.4)
may have any float dtype (`F`), independently of `q`, `k`, `v` and of each other. The default for
`.polyp` graphs is an `f16` cache with any compute dtype (owner decision of 2026-12-01, PR 131).
The op converts explicitly: new keys and values are rounded once to the cache dtype when they are
written (round to nearest, ties to even; beyond the cache dtype's range, `±inf`), and the cache is
read as `f32` (exact). This is the only place where values of different float dtypes meet without a
`core.cast`; everywhere else the strict rule above holds.

The output dtype is the input dtype unless the table says otherwise. In particular, `core.sum` and
`core.cumsum` of `i32` give `i32` (PyTorch gives `i64`; fixtures cast the reference).

#### 3.1.3 Broadcasting

Ops marked "broadcast" use PyTorch/NumPy rules: shapes are right-aligned, the shorter one is padded
on the left with `1`, and each pair of dims `(p, q)` combines as:

| `p` | `q` | Result |
|---|---|---|
| provably equal to `q` | | `p` |
| literal `1` | anything | `q` |
| anything | literal `1` | `p` |
| otherwise | | `broadcast_mismatch` error on the node |

A symbol broadcasts only against a literal `1` or a provably equal dim. A symbol is never treated as
`1`, even if it may bind to `1`, and a symbol never broadcasts against a different literal, even if
it may bind to it. Because validation proves every pair, broadcasting needs no runtime shape checks.
Three-input `core.where` broadcasts all three shapes the same way. The result rank is the largest
input rank.

#### 3.1.4 Axes

- Axis attributes (`dim`, `dims`, `start_dim`, …) use PyTorch's names and meaning.
- Negative axes are allowed and count from the end: `-1` is the last dim. For an input of rank `r`
  the valid range is `[-r, r-1]` (`core.unsqueeze`: `[-(r+1), r]`, because it refers to the output).
- Validation normalizes axes to `0…r-1` internally. Saving writes the value as written.
- An axis outside the range is `invalid_attr`. An axis list with a duplicate (after normalization)
  is `invalid_attr`.

#### 3.1.5 Rank and scalars

- Every input and output has rank 1–6. An op whose output rank would exceed 6 (`unsqueeze` of a
  rank-6 value, `embedding` of rank-6 `ids`) is `rank_too_large`.
- There is no rank 0. A **scalar** is shape `[1]`. Where PyTorch returns a 0-dim tensor (a full
  reduction with `keepdim=False`, `squeeze` of `[1]`), the result here is shape `[1]` with the same
  value, and fixtures compare it that way.
- To combine a scalar with a tensor, use broadcasting: `[1]` broadcasts against anything.

#### 3.1.6 Output ports

- Single-output ops have the port `out`.
- `core.split` with `n` sizes has ports `0`, `1`, …, `n-1` (decimal, no leading zeros):
  `"qkv:0"`, `"qkv:1"`, `"qkv:2"`.
- `core.top_k` has ports `values` and `indices`.
- `repeat` has one port per carry name (§2.6).

#### 3.1.7 Attribute types

| Type | JSON | Notes |
|---|---|---|
| `int` | integer | `i64` |
| `float` | number, or `"inf"`, `"-inf"`, `"nan"` | `f64`. Strings are needed because JSON has no infinities (masks use `-inf`) |
| `bool` | `true`/`false` | |
| `enum` | string | One of the values the op lists |
| `int[]` | array of integers | Length rules per op |
| `dim` | integer, or string | A dim expression (§2.3.1). Its symbols must be declared in `dims` |
| `dim[]` | array of `dim` | |
| `dtype` | string | `f32 f16 bf16 i64 i32 bool`, and `float` (the compute dtype, §2.2) where the op says so |
| `scalar` | number, `"inf"`/`"-inf"`/`"nan"`, or `true`/`false` | A value of the dtype the op is filling: an integer for `I` (in range for the dtype), a `float` for `F` (rounded to the dtype), a bool for `B` |

**Rounding fill values.** A `float` that fills an `F` tensor (`core.constant`, `core.full`,
`core.full_like`, `core.pad`) rounds to nearest, ties to even, first to `f32` and then to `f16` or
`bf16`, as PyTorch rounds Python floats (`torch.full`, `torch.tensor`). A finite value beyond the
dtype's range becomes `±inf` (IEEE 754).

**Shape-like arguments are attributes** (reshape target, `expand`, `slice` bounds, `pad`, `arange`,
`zeros`/`ones`/`full` shape, `top_k` `k`, `split` sizes). They are `dim` or `dim[]` attributes,
never tensor inputs, so no output shape depends on tensor values. An attribute refers to a `dims`
symbol by using its name in a dim expression: `{ "shape": ["batch * seq", 64] }`.

The rule "every dim ≥ 1" of §2.3 is for shapes. A `dim` attribute has the range its op states
(`pad` entries may be `0`, `reshape` and `expand` accept the literal `-1`, `slice` bounds may be
negative literals).

A wrong JSON type, a value outside the listed range, an unknown enum value or a wrong list length is
`invalid_attr`. More precisely, for the codes of §4.2:
- An attribute outside its own range (`pad` entry `< 0`, `top_k` `k < 1`, a `reshape` entry `0`) is
  `invalid_attr`. A literal bound that is out of range for an input dim (`top_k` `k` above the dim
  size, a negative `slice` bound below `-n`) is `shape_mismatch`. An inferred dim that folds to a
  literal `≤ 0` (an empty `slice`, a conv output) is `nonpositive_dim`.
- A `dim` attribute that uses an undeclared symbol is `invalid_dim_expr`; one that uses a declared
  symbol that no input or state shape binds is `unbound_dim`.
- A `dim` attribute with symbols whose range validation can't decide (for example `slice`
  `start ≥ 0` for `"seq - 4"`) is checked by the runtime after binding (§2.3.4 step 5).
- A missing required attribute is `missing_attr`, also where a rule asks for one of several
  (`clamp` without `min` and `max` reports `min`).

#### 3.1.8 Numerics

- Float ops follow IEEE 754 (with the backend's rounding of transcendental functions):
  `log(-1)` and `sqrt(-1)` are NaN, `rsqrt(0)` is `inf`, NaN propagates through arithmetic.
- **Integer overflow wraps** (two's complement), like PyTorch: `add`, `sub`, `mul`, `neg`, `abs`,
  `sum` and `cumsum` of integers never fail and never panic. `abs` and `neg` of the minimum value
  return it unchanged.
- **NaN in comparisons and selections**, matching PyTorch:
  - `maximum`, `minimum`, `clamp`, `max`, `min`: if any compared value is NaN, the result is NaN.
  - `argmax`, `argmin`: NaN counts as larger (and smaller) than every number, so the index of the
    first NaN is returned.
  - `top_k`: NaN counts as larger than every number.
- **Signed zero in `max`/`min`:** for `core.max` and `core.min`, a zero result follows IEEE
  754-2019's order (`-0 < +0`): `max` gives `+0` if the reduced slice holds a `+0`, else `-0`;
  `min` gives `-0` if it holds a `-0`, else `+0`. PyTorch's `amax`/`amin` return the first zero
  of the slice instead, so a fixture whose slice holds both zeros puts the expected one first.
  - `eq`, `lt`, …: NaN compares false, except `ne`, which is true.
- **Ties:** `argmax`, `argmin` and `top_k` return the lowest index among equal values. `top_k`
  output is sorted (largest first, or smallest first with `largest: false`), and equal values keep
  index order.
- **Out-of-range indices** in `core.gather`, `core.index_select` and `nn.embedding` are an error,
  never undefined behavior and never a panic. Valid indices are `0 ≤ i < size`; negative indices are
  out of range (as in PyTorch for these ops). The backend checks the index tensor before it runs
  the op and returns an error; the facade maps it to `InvalidInput`, naming the node.
- Float-to-integer `cast` truncates toward zero. NaN, infinities and values outside the integer
  range give a backend-defined value, but never undefined behavior or a panic. Fixtures avoid them.
- **Subnormals are backend-defined.** A device may treat subnormal float inputs and results as
  zero (with their sign), as GPU drivers commonly do. Results that involve subnormal values are
  therefore backend-defined. Reference results are compared on normal values only: fixtures keep
  subnormals out of their cases.
- **Half-precision transcendentals:** for `f16` and `bf16`, the transcendental ops (`exp`, `log`,
  `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`), `pow` and the `nn` activations other than `relu`
  (`leaky_relu`, `gelu`, `gelu_tanh`, `silu`, `sigmoid`, `softplus`, `mish`) compute in `f32` and
  round once to the dtype, so results don't depend on a backend's half-precision kernels. The
  output dtype is unchanged.
- **Half-precision accumulation:** for `f16` and `bf16`, `sum`, `mean`, `cumsum`, `softmax`,
  `log_softmax`, `core.matmul`, `nn.linear`, `nn.conv1d`, `nn.conv2d`, `nn.avg_pool2d`, `nn.adaptive_avg_pool2d`
  and the normalization ops (`nn.batch_norm`, `nn.layer_norm`, `nn.group_norm`, `nn.rms_norm`,
  params included) compute in `f32` and round once to the dtype. The output dtype is unchanged.
- **`transformer` ops compute in `f32` in every dtype** (§3.4): `transformer.rope` rotates in `f32`
  with an `f32` table of cosines and sines computed in `f64`, and `transformer.attention` computes
  scores, softcap, softmax and the weighted sum in `f32`, reading the KV cache as `f32` whatever its
  dtype. The output is rounded once to the dtype of `x` (`q`).

#### 3.1.9 The PyTorch column

The PyTorch column is the reference the op must match (ADR-0009): the fixture for the op runs exactly
this call with the node's attributes as arguments, and the result must agree within the tolerances
of [testing-strategy.md §2](../testing-strategy.md#2-tolerances-defaults). Where PyTorch accepts
more forms than Polypous (for example an `int` where we require `int[2]`), the call uses the form
written here.

#### 3.1.10 Training mode

A call runs in **inference mode** (the default, and the behavior of M1) or in **training mode**.
The mode belongs to the call, not to the graph: validation doesn't depend on it, and a valid graph
can be called in both modes. [runtime.md §3.1](runtime.md#31-mode) says how a call carries the mode
and which checks a training-mode call adds (compute dtype `f32`, one use per running statistic,
at least 2 values per channel for `batch_norm`).

- Only two ops behave differently in training mode: `nn.batch_norm` normalizes with the batch
  statistics and returns updated running statistics, and `nn.dropout` with `p > 0` zeroes random
  elements (§3.3). Every other op computes the same in both modes.
- A training-mode call carries a `seed` and a `step` (both `u64`), which key the dropout masks
  (§3.1.12).
- The mode and gradients are independent. Gradients come from tracked params and inputs
  ([ADR-0014](../adr/0014-training-on-dyntensor-with-own-optimizers.md)), and an inference-mode
  call records them the same way.
- In M2, training mode requires the compute dtype `f32` (owner decision 6 for M2, §3.1.11).
- Training mode adds the attribute `momentum` to `nn.batch_norm` (with a default) and changes no
  inference result, so it is not a new opset version (§5): `nn` stays at version 1.

#### 3.1.11 Gradients

The "Diff." column says which inputs and params of an op get gradients: "yes" means every float
input and every param, except `batch_norm`'s running statistics, which never get one (§3.3).
Integer and bool values never have gradients. An op marked "no" passes no gradient to its inputs.

**Reference.** An op's gradient is the one PyTorch's autograd computes for the call in the PyTorch
column (with the argument forms written there, §3.1.9), at the same inputs and upstream gradient,
within the gradient tolerance of [testing-strategy.md §2](../testing-strategy.md#2-tolerances-defaults).
The training-mode ops use their training-mode call (§3.3). Gradients add up over every use of a
value: a value read by several nodes, a param used by several nodes or by every iteration of a
`repeat` (a `params_prefix` without `{i}`), and repeated indices of `core.gather`,
`core.index_select` and `nn.embedding` all receive the sum.

**Finite inputs.** Where every input of the op and its upstream gradient `g` are finite, the
gradient is PyTorch's, also where that is `±inf` or NaN: for example `sqrt'(0) = +inf`,
`rsqrt'(0) = -inf`, `log'(0) = +inf`, and the gradients of `div` at `b = 0`. At `x = -0` the sign
follows the formulas `g / (2 · sqrt(x))`, `-g · rsqrt(x)³ / 2` and `g / x` with `sqrt(-0) = -0`
(IEEE 754), as in PyTorch: `sqrt'(-0) = -inf`, `rsqrt'(-0) = +inf` and `log'(-0) = -inf` for
`g > 0`. Where the derivative is not unique (ties and kinks), PyTorch's choice is binding, as
follows (checked against PyTorch 2.15.0, #72):

| Op | Where | Gradient |
|---|---|---|
| `core.max`, `core.min` | `k` elements of a reduced slice equal the result | each gets `g / k` (`torch.amax`/`amin` split it evenly) |
| `core.maximum`, `core.minimum` | `a = b` | `g / 2` to `a` and `g / 2` to `b` |
| `nn.max_pool2d` | several elements of a window equal its maximum | all of `g` to the first of them, in the window's row-major order (`kh`, then `kw`); overlapping windows add up |
| `core.top_k` | equal values | to the elements at the returned `indices` (§3.1.8 ties) |
| `core.clamp` | `x = min` or `x = max` (also `min = max`) | `0`. `g` passes only where `min < x < max` (with one bound: `x > min`, or `x < max`) |
| `core.where` | — | `g` to `a` where `cond` is true, to `b` elsewhere, `0` to the other |
| `core.abs` | `x = 0` (also `-0`) | `0` |
| `nn.relu` | `x = 0` (also `-0`) | `0` |
| `nn.leaky_relu` | `x = 0` (also `-0`) | `negative_slope · g` |
| `nn.softplus` | `β·x = 0` | `g / 2` (`= σ(0)`). Above the threshold (`β·x > threshold`), `g` |
| `core.sqrt` | `x = 0` | `g / (2 · sqrt(x))`, so `+inf` for `g > 0` |
| `core.pow` | `b = 0` | `∂/∂a = 0` (also at `a = 0`) |
| `core.pow` | `a = 0` and `b ≥ 0` | `∂/∂b = 0` |
| `core.pow` | elsewhere | `∂/∂a = g · b · a^(b-1)`, `∂/∂b = g · a^b · ln(a)`: NaN for `a < 0`, `±inf` at `a = 0` with `b < 0` or `0 < b < 1` |

- `clamp`: this is PyTorch's form with scalar bounds, which the PyTorch column uses
  (`torch.clamp(x, min, max)` with the attributes as Python numbers). PyTorch's form with tensor
  bounds gives `g / 2` at a bound and is not the reference.
- `max_pool2d`: a window that lies entirely in the padding (possible with `dilation > 1`, §3.3)
  reads no element and passes no gradient. PyTorch 2.15.0's CPU backward corrupts its heap in that
  case (`malloc(): invalid size`), so it has no fixture.

**Non-finite inputs.** Where an input of the op or its upstream gradient is NaN or `±inf`, the
gradient is unspecified: any value, but never a panic, and the backward pass completes. PyTorch's
own results there are irregular and are not the reference. For example (informative): `amax` of a
slice holding NaN gives NaN to the whole slice, `maximum(NaN, 1)` passes `g` to both inputs,
`clamp(NaN)` gives `0` with scalar bounds and `g` with tensor bounds, `relu'(NaN) = 1`, and
`max_pool2d` sends the gradient to a NaN in the window.

**Inference-only ops (M3).** An op whose Diff. column says "no (inference only)" has no gradient
in this version (owner decision D8 for M3, #129): the `transformer` ops of §3.4. They are not
differentiable "no" ops like the comparisons, which pass no gradient and are fine in training; a
graph that contains one can't be trained at all, because a model whose gradient silently stops at
the attention would train wrong. So:
- a training-mode call of a graph that contains an inference-only op (after expanding repeats) fails
  before any node runs with `UnsupportedOperation` naming the first such node in plan order
  ([runtime.md §3.1](runtime.md#31-mode));
- an inference-mode call whose given params or inputs carry autodiff tracking (§3.1.10) fails the
  same way, before any node runs, if the graph contains an inference-only op;
- the trainer refuses such a graph when it is created, with the same error (training.md §2.10
  step 2, which already refuses graphs with state, gets this check with the implementation task).

Gradients for them are later work; adding them changes no inference result, so it is not a new
opset version (§5).

**Dtypes.** Gradients are `f32` only in M2 (owner decision 6 for M2): the trainer and training mode
require the compute dtype `f32`, and other compute dtypes are `UnsupportedOperation`
([training.md](training.md), [runtime.md §3.1](runtime.md#31-mode)). A graph that casts values to
`f16` or `bf16` inside gets gradients through them by the same rules, but M2's reference tests cover
`f32` only. The `f16`/`bf16` compute paths of §3.1.8 are not part of M2's gradients.

#### 3.1.12 Random values

Dropout masks (§3.3) and initial values (§2.4.1) come from one Polypous generator on the host,
never from a device RNG (owner decision 2 for M2,
[ADR-0014](../adr/0014-training-on-dyntensor-with-own-optimizers.md)). They are therefore the same
on every device and backend, and independent of threads and of the order in which nodes run. The
generator is SplitMix64 (Steele, Lea and Flood, 2014) used as a counter-based hash: value `i` of a
stream is a hash of the stream's key and `i`, so no generator state is kept or saved.

All arithmetic is on `u64` and wraps (modulo 2^64); `^` is exclusive or and `>>` a logical shift.

```text
GAMMA = 0x9E3779B97F4A7C15

mix(z):         z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
                z = (z ^ (z >> 27)) * 0x94D049BB133111EB
                return z ^ (z >> 31)

fnv1a(label):   h = 0xCBF29CE484222325
                for each byte b of label:  h = (h ^ b) * 0x00000100000001B3
                return h

stream_key(seed, step, label) = mix(mix(seed ^ GAMMA) ^ mix(step) ^ fnv1a(label))
draw(key, i)                  = mix(key + (i + 1) * GAMMA)
```

**Streams.** Labels are ASCII strings:

| Use | `seed` | `step` | `label` |
|---|---|---|---|
| `nn.dropout` | the call's `seed` | the call's `step` | `"dropout:"` + the node path of [runtime.md §5](runtime.md#5-errors) (`drop1`, `layers[3]/drop`, `outer[1]/inner[0]/drop`) |
| `init` (§2.4.1) | the training seed | `0` | `"init:"` + the param name |
| Text-generation sampling ([pipelines.md §2.5](pipelines.md#25-sampler)) | the request's `seed` | the number of tokens the request sampled before | `"sample"` |

- A node inside a `repeat` has a different path, and so a different stream, in each iteration.
- `:` appears in neither node paths nor param names, so a dropout label never equals an init label,
  and `"sample"` (without `:`) equals neither. Sampling draws only `U(0)` of each step's key.
  Two different labels hash to the same `fnv1a` value with a probability of about 2^-64 per pair;
  that would only correlate two streams.

**Values from draws.** In `f64`, from `z = draw(key, i)`:

- `u24(z) = (z >> 40) · 2^-24`, uniform in `[0, 1)` on a grid of 2^-24. Exact in `f32` and `f64`.
  Dropout uses it.
- `U(i) = (z >> 11) · 2^-53`, uniform in `[0, 1)` on a grid of 2^-53. Exact in `f64`.
- `N(i)`, standard normal by the Box–Muller transform, one value from each pair of draws:
  `v1 = ((draw(key, 2i) >> 11) + 1) · 2^-53` (in `(0, 1]`, so the logarithm is finite),
  `v2 = (draw(key, 2i + 1) >> 11) · 2^-53`, and `N(i) = sqrt(-2 · ln(v1)) · cos(TAU · v2)`, with
  `TAU` the `f64` nearest to 2π (Rust's `std::f64::consts::TAU`).

Every index `i` (and `2i + 1`) of a tensor that can be allocated is far below 2^63, so the counters
don't wrap.

**Exactness.** Everything above except `ln` and `cos` is exact or correctly rounded in IEEE 754
(integer arithmetic, multiplication by powers of two, `+`, `-`, `·`, `/`, `sqrt`). So the streams,
`u24`, `U`, dropout masks and the initial values of `zeros`, `ones`, `constant`, `uniform`,
`kaiming_uniform` and `xavier_uniform` are bit-identical on every platform and in every correct
implementation. `ln` and `cos` come from the platform's math library, which IEEE 754 doesn't require
to round correctly; the values of `normal`, `kaiming_normal` and `xavier_normal` may therefore
differ between platforms in the last bit of the `f64` result, which after rounding to `f32` rarely
shows and is then 1 ulp. Their reference test allows 1 ulp (`f32`); the others are bit-exact.

**Known values** (for tests of an implementation):

| Quantity | Value |
|---|---|
| `draw(0, 0)` (SplitMix64's first output for seed 0) | `0xE220A8397B1DCDAF` |
| `fnv1a("a")` | `0xAF63DC4C8601EC8C` |
| `stream_key(42, 7, "dropout:layers[3]/drop")` | `0x559FE2396A2BE18C` |
| `draw` 0–3 of that key | `0xDEAFBD2049BBA567`, `0x97B9C0C7F5A35D08`, `0xC5DA3B226895E44F`, `0x09407FF20490E439` |
| their `u24` | `0.8698690533638`, `0.5926780700683594`, `0.7728611826896667`, `0.036140382289886475` |
| `stream_key(42, 0, "init:fc1.weight")` | `0x4A64D327A84495D0` |
| `U(0)`, `U(1)`, `U(2)` of that key | `0.9418494217379093`, `0.952777646315502`, `0.21886262424309422` |
| `N(0)`, `N(1)`, `N(2)` of that key (`f64`) | `0.33102468465391816`, `1.1951877566467608`, `0.2241557644014358` |
| `kaiming_uniform` (`a = 0`) of `fc1.weight` `[128, 784]`, seed 42, elements 0–2 (`f32`) | `0.077307545`, `0.07921959`, `-0.049188793` |

The generator's statistical test (uniformity of `u24`, dropout rates, moments of `N`) belongs to
[testing-strategy.md](../testing-strategy.md).

### 3.2 `core` (v1, M1)

No `core` op has params.

#### Elementwise

Binary ops broadcast `a` and `b` (§3.1.3). Their output shape is the broadcast shape.

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.add` | `a`: `N`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.add(a, b)` |
| `core.sub` | `a`: `N`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.sub(a, b)` |
| `core.mul` | `a`: `N`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.mul(a, b)` |
| `core.div` | `a`: `F`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.div(a, b)` |
| `core.pow` | `a`: `F`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.pow(a, b)` |
| `core.maximum` | `a`: `N`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.maximum(a, b)` |
| `core.minimum` | `a`: `N`, `b`: `T` | — | `out`: `T` | broadcast | yes | `torch.minimum(a, b)` |
| `core.neg` | `x`: `N` | — | `out`: `T` | `x.shape` | yes | `torch.neg(x)` |
| `core.abs` | `x`: `N` | — | `out`: `T` | `x.shape` | yes | `torch.abs(x)` |
| `core.exp` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.exp(x)` |
| `core.log` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.log(x)` |
| `core.sqrt` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.sqrt(x)` |
| `core.rsqrt` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.rsqrt(x)` |
| `core.sin` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.sin(x)` |
| `core.cos` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.cos(x)` |
| `core.tanh` | `x`: `F` | — | `out`: `T` | `x.shape` | yes | `torch.tanh(x)` |
| `core.clamp` | `x`: `N` | `min: scalar?`, `max: scalar?` | `out`: `T` | `x.shape` | yes | `torch.clamp(x, min, max)` |
| `core.where` | `cond`: `B`, `a`: `A`, `b`: `T` | — | `out`: `T` | broadcast of all three | yes (`a`, `b`) | `torch.where(cond, a, b)` |

- `div` and `pow` take floats only. Integer division has two common meanings (C truncation, Python
  floor) and PyTorch's `torch.div` of integers returns a float, which the strict dtype rule
  forbids. Graphs that need it cast to a float dtype first.
- `pow`: the exponent is a tensor. For `x²`, use a `[1]` constant and broadcasting, or `mul(x, x)`.
- `clamp`: at least one of `min` and `max` is required. If both are given, `min > max` is
  `invalid_attr` (PyTorch's result for it is surprising). A NaN bound is allowed (it compares
  false, so it is not `min > max`); the result is NaN (§3.1.8).

#### Comparison and logic

Binary ops broadcast. Outputs are `bool`. None is differentiable.

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.eq` | `a`: `A`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.eq(a, b)` |
| `core.ne` | `a`: `A`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.ne(a, b)` |
| `core.lt` | `a`: `N`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.lt(a, b)` |
| `core.le` | `a`: `N`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.le(a, b)` |
| `core.gt` | `a`: `N`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.gt(a, b)` |
| `core.ge` | `a`: `N`, `b`: `T` | — | `out`: `B` | broadcast | no | `torch.ge(a, b)` |
| `core.and` | `a`: `B`, `b`: `B` | — | `out`: `B` | broadcast | no | `torch.logical_and(a, b)` |
| `core.or` | `a`: `B`, `b`: `B` | — | `out`: `B` | broadcast | no | `torch.logical_or(a, b)` |
| `core.not` | `x`: `B` | — | `out`: `B` | `x.shape` | no | `torch.logical_not(x)` |

#### Shape

All inputs `x`: `A`, outputs `T`. Differentiable for float `x`.

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.reshape` | `x`: `A` | `shape: dim[]` (1–6 entries) | `out`: `T` | `shape`, see note | yes | `torch.reshape(x, shape)` |
| `core.flatten` | `x`: `A` | `start_dim: int = 0`, `end_dim: int = -1` | `out`: `T` | dims `start_dim…end_dim` replaced by their product | yes | `torch.flatten(x, start_dim, end_dim)` |
| `core.permute` | `x`: `A` | `dims: int[]` (a permutation, length `r`) | `out`: `T` | `[d(dims[0]), …]` | yes | `torch.permute(x, dims)` |
| `core.transpose` | `x`: `A` | `dim0: int`, `dim1: int` | `out`: `T` | `d(dim0)` and `d(dim1)` swapped | yes | `torch.transpose(x, dim0, dim1)` |
| `core.squeeze` | `x`: `A` | `dim: int[]?` | `out`: `T` | listed dims removed; see note | yes | `torch.squeeze(x, dim)` |
| `core.unsqueeze` | `x`: `A` | `dim: int` | `out`: `T` | a `1` inserted at `dim` | yes | `torch.unsqueeze(x, dim)` |
| `core.expand` | `x`: `A` | `shape: dim[]` (`r`–6 entries) | `out`: `T` | `shape`, see note | yes | `x.expand(shape)` |
| `core.concat` | `xs`: `A`, variadic (1–1024), all `T` | `dim: int` | `out`: `T` | `dim` is the sum; other dims provably equal | yes | `torch.cat(xs, dim)` |
| `core.split` | `x`: `A` | `dim: int`, `sizes: dim[]` (1–1024 entries) | `0`…`n-1`: `T` | port `j` has `sizes[j]` at `dim` | yes | `torch.split(x, sizes, dim)` |
| `core.slice` | `x`: `A` | `dim: int`, `start: dim = 0`, `end: dim?`, `step: int = 1` (≥ 1) | `out`: `T` | see note | yes | `x[(slice(None),) * dim + (slice(start, end, step),)]` |
| `core.pad` | `x`: `A` | `pad: dim[]` (even length 2…`2r`), `mode: enum = "constant"` (`constant`), `value: scalar = 0` | `out`: `T` | see note | yes | `F.pad(x, pad, mode, value)` |

- `reshape`: no `0` entries. At most one entry may be the literal `-1`; its size is the input element
  count divided by the product of the other entries. That division must be exact on normal forms:
  the product of the other entries must be a single term `c * m` that divides every term of the
  input's element count. Otherwise (and if the element counts are not provably equal)
  `shape_mismatch`.
- `squeeze`: `dim`, if given, is non-empty (as for the reductions). With `dim`, every listed dim must
  be the literal `1` (`invalid_attr` otherwise; PyTorch silently keeps non-1 dims, but a symbolic
  dim can't be decided at validation). Without `dim`, every
  literal-`1` dim is removed; symbolic dims are never removed, even if they bind to `1`. If every dim
  is removed, the result is `[1]`.
- `expand`: right-aligned against `x.shape`, new leading dims allowed. An entry `-1` keeps the input
  dim (not allowed for new leading dims). Every other entry must be provably equal to the input dim,
  or the input dim is the literal `1`.
- `slice`: `start` and `end` may be negative **integer literals**, which count from the end (`n + v`);
  expressions are never negative (`InvalidInput` at runtime if one evaluates below 0). Missing `end`
  means `n`. As in PyTorch, `start` and `end` are clamped to `n`. The output dim is
  `(min(end, n) - min(start, n) + step - 1) // step`, which must be ≥ 1.
  A negative literal below `-n` is `shape_mismatch` when `n` is a literal. A literal bound `≤ 1`
  needs no clamp (every dim is `≥ 1`), so inference writes `min(v, n)` only for other bounds:
  slicing `[seq]` with `end: -1` gives `seq - 1`, not an opaque `min`.
- `pad`: as in `F.pad`, `pad` lists `(left, right)` pairs starting from the **last** dim. Entries are
  ≥ 0 (no cropping). Each padded dim becomes `d + left + right`. M1 supports only `mode: "constant"`.
  The default `value` `0` means the zero of `x`'s dtype (`false` for `bool`); a given `value`
  follows the `scalar` rule of §3.1.7.

#### Indexing

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.gather` | `x`: `A`, `index`: `I` (rank `r`) | `dim: int` | `out`: `T` | `index.shape` | yes (`x`) | `torch.gather(x, dim, index)` |
| `core.index_select` | `x`: `A`, `index`: `I` (rank 1) | `dim: int` | `out`: `T` | `x.shape` with `d(dim)` replaced by `index.shape[0]` | yes (`x`) | `torch.index_select(x, dim, index)` |

- `gather`: for every axis other than `dim`, the `index` dim must be provably equal to the `x` dim, or
  both are literals with `index ≤ x` (PyTorch allows `≤`; a symbolic `≤` can't be proven).
- Out-of-range indices: §3.1.8.

#### Creation

These ops have no tensor inputs (except `full_like`) and are not differentiable.

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.constant` | — | `dtype: dtype` (`float` allowed), `shape: int[]` (literals, 1–6 entries), `values: scalar[]` | `out`: `dtype` | `shape` | no | `torch.tensor(values, dtype=dtype).reshape(shape)` |
| `core.arange` | — | `start: dim = 0`, `end: dim`, `step: int = 1` (≥ 1), `dtype: dtype = "i64"` (`N` or `float`) | `out`: `dtype` | `[(end - start + step - 1) // step]` | no | `torch.arange(start, end, step, dtype=dtype)` |
| `core.zeros` | — | `shape: dim[]` (1–6 entries), `dtype: dtype = "f32"` (`float` allowed) | `out`: `dtype` | `shape` | no | `torch.zeros(shape, dtype=dtype)` |
| `core.ones` | — | `shape: dim[]` (1–6 entries), `dtype: dtype = "f32"` (`float` allowed) | `out`: `dtype` | `shape` | no | `torch.ones(shape, dtype=dtype)` |
| `core.full` | — | `shape: dim[]` (1–6 entries), `value: scalar`, `dtype: dtype = "f32"` (`float` allowed) | `out`: `dtype` | `shape` | no | `torch.full(shape, value, dtype=dtype)` |
| `core.full_like` | `x`: `A` | `value: scalar`, `dtype: dtype?` (default: `x`'s dtype; `float` allowed) | `out`: `dtype` | `x.shape` | no | `torch.full_like(x, value, dtype=dtype)` |

- `constant`: `values` is row-major and has exactly as many entries as `shape` has elements, at
  most 65,536. Larger constants are params.
- `arange`: `start` and `end` are evaluated at runtime (they may use symbols); `start ≥ 0` and the
  length must be ≥ 1. For float dtypes, values are exact while they are below 2^24 (`f32`), 2^11
  (`f16`) or 2^8 (`bf16`).
- `dtype: "float"` means the compute dtype (§2.2); scalar values are rounded to it. In fixtures,
  the PyTorch call gets the resolved dtype.
- `full_like` replaces the earlier `like`: shape (and by default dtype) come from `x`, values from
  `value`. `zeros_like`/`ones_like` are `full_like` with `0`/`1`.

#### Reduction

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.sum` | `x`: `N` | `dim: int[]?` (non-empty), `keepdim: bool = false` | `out`: `T` | reduced, see note | yes | `torch.sum(x, dim, keepdim)` |
| `core.mean` | `x`: `F` | `dim: int[]?` (non-empty), `keepdim: bool = false` | `out`: `T` | reduced | yes | `torch.mean(x, dim, keepdim)` |
| `core.max` | `x`: `N` | `dim: int[]?` (non-empty), `keepdim: bool = false` | `out`: `T` | reduced | yes | `torch.amax(x, dim, keepdim)` |
| `core.min` | `x`: `N` | `dim: int[]?` (non-empty), `keepdim: bool = false` | `out`: `T` | reduced | yes | `torch.amin(x, dim, keepdim)` |
| `core.argmax` | `x`: `N` | `dim: int`, `keepdim: bool = false`, `dtype: dtype = "i64"` (`I`) | `out`: `dtype` | reduced | no | `torch.argmax(x, dim, keepdim)` |
| `core.argmin` | `x`: `N` | `dim: int`, `keepdim: bool = false`, `dtype: dtype = "i64"` (`I`) | `out`: `dtype` | reduced | no | `torch.argmin(x, dim, keepdim)` |

- Reduced shape: without `dim`, all dims are reduced. Reduced dims become `1` with `keepdim: true` and
  are removed otherwise. If every dim is removed, the result is `[1]` (§3.1.5).
- `max`/`min` reduce values only (PyTorch's `amax`/`amin`). There is no `(values, indices)` form;
  use `argmax`/`argmin` for indices.
- `argmax`/`argmin`: `dim` is required (PyTorch's flattening form is `reshape` + `argmax`).
  `dtype: "i32"` exists for devices without `i64`; the reference result is cast.

#### Linear algebra

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.matmul` | `a`: `F` (rank ≥ 2), `b`: `T` (rank ≥ 2) | — | `out`: `T` | `[batch…, n, m]`, see note | yes | `torch.matmul(a, b)` |

- `a` is `[…, n, k]`, `b` is `[…, k, m]`. The two `k` must be provably equal. The batch dims (all but
  the last two) broadcast (§3.1.3). Rank-1 operands are not allowed (PyTorch's vector forms change
  the output rank); use `unsqueeze`. `f16`/`bf16` compute in `f32` and round once (§3.1.8).

#### Other

| Op | Inputs | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|
| `core.cast` | `x`: `A` | `dtype: dtype` (`float` allowed) | `out`: `dtype` | `x.shape` | float → float only | `x.to(dtype)` |
| `core.softmax` | `x`: `F` | `dim: int` | `out`: `T` | `x.shape` | yes | `torch.softmax(x, dim)` |
| `core.log_softmax` | `x`: `F` | `dim: int` | `out`: `T` | `x.shape` | yes | `torch.log_softmax(x, dim)` |
| `core.cumsum` | `x`: `N` | `dim: int` | `out`: `T` | `x.shape` | yes | `torch.cumsum(x, dim)` |
| `core.top_k` | `x`: `F` | `k: dim` (≥ 1, ≤ `d(dim)`), `dim: int = -1`, `largest: bool = true`, `dtype: dtype = "i64"` (`I`) | `values`: `T`, `indices`: `dtype` | `x.shape` with `d(dim)` replaced by `k` | yes (`values`) | `torch.topk(x, k, dim, largest, sorted=True)` |

- `cast`: any dtype to any dtype. Casting to the same dtype is a no-op. To `bool`: non-zero is
  `true`. From `bool`: `true` is `1`. Float to integer: §3.1.8.
- `top_k`: floats only in M1 (sampling works on logits). Output is always sorted; ties and NaN:
  §3.1.8. `torch.topk` leaves the order of equal values open, so fixtures use the stable sort it
  otherwise equals, `torch.sort(x, dim, descending=largest, stable=True)` cut to the first `k`.

### 3.3 `nn` (v1, M1)

All `nn` ops take float inputs. Their params are graph params with dtype `float`, seen in the
compute dtype `C` (§2.2), so a float input `x` must have dtype `C`. **Quantized params (M3):** the
`weight` of `nn.linear` and of `nn.embedding` may be stored quantized and stays quantized on the
device; every other param in quantized storage is dequantized when loading (§2.2, notes below).
Param shapes are literals, so channel dims of `x` that must match a param must be
provably equal to that literal. Optional params are marked `?`.

#### Layers

| Op | Inputs | Params | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|---|
| `nn.linear` | `x`: `C`, `[…, in]` | `weight` `[out, in]`, `bias?` `[out]` | — | `out`: `C` | `[…, out]` | yes | `F.linear(x, weight, bias)` |
| `nn.embedding` | `ids`: `I`, rank 1–5 | `weight` `[num, dim]` | — | `out`: `C` | `ids.shape + [dim]` | yes (`weight`) | `F.embedding(ids, weight)` |
| `nn.conv1d` | `x`: `C`, `[N, C_in, L]` | `weight` `[C_out, C_in/groups, k]`, `bias?` `[C_out]` | `stride: int = 1`, `padding: int = 0`, `dilation: int = 1`, `groups: int = 1` | `out`: `C` | `[N, C_out, L_out]` | yes | `F.conv1d(x, weight, bias, stride, padding, dilation, groups)` |
| `nn.conv2d` | `x`: `C`, `[N, C_in, H, W]` | `weight` `[C_out, C_in/groups, kh, kw]`, `bias?` `[C_out]` | `stride: int[2] = [1, 1]`, `padding: int[2] = [0, 0]`, `dilation: int[2] = [1, 1]`, `groups: int = 1` | `out`: `C` | `[N, C_out, H_out, W_out]` | yes | `F.conv2d(x, weight, bias, stride, padding, dilation, groups)` |
| `nn.max_pool2d` | `x`: `C`, `[N, C, H, W]` | — | `kernel_size: int[2]`, `stride: int[2]?` (default `kernel_size`), `padding: int[2] = [0, 0]`, `dilation: int[2] = [1, 1]` | `out`: `C` | `[N, C, H_out, W_out]` | yes | `F.max_pool2d(x, kernel_size, stride, padding, dilation)` |
| `nn.avg_pool2d` | `x`: `C`, `[N, C, H, W]` | — | `kernel_size: int[2]`, `stride: int[2]?` (default `kernel_size`), `padding: int[2] = [0, 0]`, `count_include_pad: bool = true` | `out`: `C` | `[N, C, H_out, W_out]` | yes | `F.avg_pool2d(x, kernel_size, stride, padding, count_include_pad=count_include_pad)` |
| `nn.adaptive_avg_pool2d` | `x`: `C`, `[N, C, H, W]` | — | `output_size: int[2]` (≥ 1) | `out`: `C` | `[N, C, oh, ow]` | yes | `F.adaptive_avg_pool2d(x, output_size)` |
| `nn.dropout` | `x`: `C` | — | `p: float = 0.5` (`0 ≤ p < 1`) | `out`: `C` | `x.shape` | yes | `F.dropout(x, p, training=t)`, `t` = training mode; see note |

- The input `x` of `nn` ops has dtype `C`; the tables write it as `C`, and the allowed class is `F`.
- `linear`: `x` has rank 1–6; its last dim must be provably equal to `in`.
- `embedding`: the output rank is the rank of `ids` + 1, so `ids` has rank ≤ 5. Out-of-range
  indices: §3.1.8. `padding_idx`, `max_norm` and sparse gradients are not supported.
- **Quantized `weight` (M3, §2.2).** `linear` with a quantized `weight` computes
  `x · dequant(weight)ᵀ + bias`, where `dequant` is the format's exact `f32` dequantization
  ([quantization.md §2](quantization.md#2-block-layouts)), accumulating in `f32` and
  rounding once to `C`; `bias` is never quantized. The runtime picks `qmatvec` or `qmatmul` by the
  number of rows of `x` (the product of all its dims but the last), which changes no result beyond
  quantization.md §6's tolerance. `embedding` with a quantized `weight` gives the rows
  `dequant(weight)[ids]`, rounded once to `C`: exact for `C = f32`. Validation, shapes and the
  out-of-range index rule are unchanged. Quantized weights are inference only in M3: a trainer can't
  train them, and a training-mode call or tracked params never see them, because a trainer gives its
  own `f32` params ([runtime.md §3.2](runtime.md#32-params-given-by-the-caller)).
- Conv and pool output size per spatial dim (`H` with `kh`, `s`, `p`, `dl`; pools use the kernel
  size as `k` and `dl = 1` where there is no dilation):
  `H_out = (H + 2*p - dl*(k - 1) - 1) // s + 1`, which must be ≥ 1.
- Conv: `stride` and `dilation` entries ≥ 1, `padding` ≥ 0, `groups` ≥ 1 and divides both `C_in` and
  `C_out`. `x`'s `C_in` must be provably equal to `weight.shape[1] * groups`. Only zero padding
  (PyTorch's `padding_mode="zeros"`); string paddings (`"same"`, `"valid"`) are not supported.
- Pools: `padding` entries ≤ `kernel_size / 2` (integer division, as in PyTorch). `ceil_mode`,
  `return_indices` and `divisor_override` are not supported (always PyTorch's defaults).
  `max_pool2d` pads with `-inf`, and a NaN in a window gives NaN. With `dilation` > 1 a window can
  lie entirely in the padding (`H = 2`, `kh = 2`, `p = 1`, `dl = 3` reads rows `-1` and `2`); its
  result is `-inf`, as in PyTorch. When a window's maximum is a zero and the window holds both
  `0` and `-0`, which zero `max_pool2d` returns is backend-defined (PyTorch returns the first in
  the window's row-major order); the gradient rule of §3.1.11 is unaffected.
- `adaptive_avg_pool2d`: output cell `i` averages input rows `floor(i*H/oh)` to
  `ceil((i+1)*H/oh) - 1`, as in PyTorch.
- `dropout` in inference mode is the identity (`out = x`), for every `p`. In training mode
  (§3.1.10), as PyTorch's `F.dropout(x, p, training=True)` on the CPU, but with Polypous masks:
  - `p = 0` is the identity and draws nothing.
  - Otherwise element `i` of `x` (row-major index at the bound shape) is kept if
    `u24(draw(key, i)) ≥ p`, compared in `f64`, with `key = stream_key(seed, step, "dropout:" +
    node path)` from the call (§3.1.12), and dropped otherwise. Each element is kept with
    probability `1 - p` (to within 2^-24).
  - `out = x · m`, in `f32`, where `m = s` for a kept element and `0` for a dropped one, and
    `s = 1 / (1 - p)` is computed as PyTorch's CPU kernel computes it: `1 - p` in `f64`, rounded to
    `f32`, then the division in `f32`. Because `out` is a product, NaN or `±inf` in `x` gives NaN
    at a dropped element, as in PyTorch.
  - The gradient is `g · m`, with the same mask.
  - Fixtures can't reproduce PyTorch's masks, which come from PyTorch's generator. The op's
    reference test therefore takes the mask as an input and checks output and gradient against
    PyTorch's `x * (mask / (1 - p))` (`mask` a float tensor of 0 and 1), which is what
    `F.dropout` computes for that mask. The masks themselves are tested statistically and against
    the known values of §3.1.12 (testing-strategy.md).
- Unbatched inputs (PyTorch's conv/pool on rank 2 or 3 without `N`) are not supported; `unsqueeze`.

#### Normalization

| Op | Inputs | Params | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|---|
| `nn.batch_norm` | `x`: `C`, `[N, C, …]`, rank 2–6 | `running_mean` `[C]`, `running_var` `[C]`, `weight?` `[C]`, `bias?` `[C]` | `eps: float = 1e-5` (> 0), `momentum: float = 0.1` (`0 ≤ momentum ≤ 1`) | `out`: `C` | `x.shape` | yes (`x`, `weight`, `bias`) | `F.batch_norm(x, running_mean, running_var, weight, bias, training=t, momentum=momentum, eps=eps)`, `t` = training mode |
| `nn.layer_norm` | `x`: `C` | `weight?` `normalized_shape`, `bias?` `normalized_shape` | `normalized_shape: int[]?` (1…`r` entries), `eps: float = 1e-5` (> 0) | `out`: `C` | `x.shape` | yes | `F.layer_norm(x, normalized_shape, weight, bias, eps)` |
| `nn.group_norm` | `x`: `C`, `[N, C, …]`, rank 2–6 | `weight?` `[C]`, `bias?` `[C]` | `num_groups: int` (≥ 1, divides `C`), `eps: float = 1e-5` (> 0) | `out`: `C` | `x.shape` | yes | `F.group_norm(x, num_groups, weight, bias, eps)` |
| `nn.rms_norm` | `x`: `C` | `weight?` `normalized_shape` | `normalized_shape: int[]?` (1…`r` entries), `eps: float` (> 0) | `out`: `C` | `x.shape` | yes | `F.rms_norm(x, normalized_shape, weight, eps)` |

- `batch_norm` in inference mode normalizes with the running statistics, per channel:
  `out = (x - running_mean) / sqrt(running_var + eps) · weight + bias`. Nothing is updated, and
  `momentum` has no effect.
- `batch_norm` in training mode (§3.1.10) is PyTorch's `F.batch_norm(…, training=True,
  momentum=momentum)`:
  - `n` is the number of values per channel: `N` times the product of the dims after `C`. `n ≥ 2`
    is required. With `n = 1` the call fails with `InvalidInput` naming the node, checked with the
    bound shapes before any node runs ([runtime.md §3](runtime.md#3-calls)). PyTorch raises too
    ("Expected more than 1 value per channel when training"). Validation can't check it, because
    it doesn't know the mode.
  - It normalizes with the batch statistics over every dim except `C`: the mean `mean_c` and the
    biased variance `var_c = mean((x - mean_c)²)`.
    `out = (x - mean_c) / sqrt(var_c + eps) · weight + bias`. The gradient flows through `mean_c`
    and `var_c` to `x`, as in PyTorch.
  - It doesn't read the running statistics. The call returns their new values
    ([runtime.md §3.3](runtime.md#33-running-statistics)):
    `running_mean' = (1 - momentum) · running_mean + momentum · mean_c` and
    `running_var' = (1 - momentum) · running_var + momentum · var_c · n / (n - 1)` (the unbiased
    variance). They are computed in `f32` from values without autodiff tracking, with `momentum`,
    `1 - momentum` and `n / (n - 1)` computed in `f64` and rounded once to `f32`. `momentum = 0`
    keeps the running statistics, `1` replaces them with the batch statistics.
  - PyTorch's `momentum=None` (a cumulative average, with the `num_batches_tracked` counter) is not
    supported. PyTorch also accepts a `momentum` outside `[0, 1]`, which extrapolates; here that is
    `invalid_attr`.
- `running_mean` and `running_var` are params in both modes (owner decision 7 for M2), so PyTorch's
  `state_dict` names and the M1 weights keep working. They are never differentiable and never
  trained, whatever `trainable` says (§2.4). In training mode the caller writes the returned values
  back ([training.md](training.md)). A training-mode call requires each of them to have exactly one
  use ([runtime.md §3.1](runtime.md#31-mode)).
- `layer_norm`, `rms_norm`: `normalized_shape` lists literal dims that must be provably equal to the
  trailing dims of `x`. The params have exactly that shape. Without the attribute, it is the shape
  of `weight`; without both, `missing_attr`.
- `group_norm`, `batch_norm`: `C` must be a literal (it is checked against param shapes and
  `num_groups`).
- `rms_norm`: `eps` is required. PyTorch's default (`None`, meaning the dtype's machine epsilon)
  differs between dtypes, and models always state their epsilon.
- `rms_norm` and the LLM families of M3, checked against transformers 5.24.1's `LlamaRMSNorm`,
  `MistralRMSNorm`, `Qwen2RMSNorm`, `Phi3RMSNorm` and `Gemma2RMSNorm`: all compute
  `x · rsqrt(mean(x²) + eps)` over the last dim in `f32`, with `eps` inside the square root, as
  `nn.rms_norm` does (`normalized_shape` = `[hidden]`). Two differences, neither needing a new op:
  - **Gemma 2** multiplies by `1 + weight` (its stored weights are offsets from 1). The graph uses
    plain `nn.rms_norm` with the weight `1 + w`: llama.cpp's converter already stores `1 + w` in
    GGUF files (`norm.weight` tensors, `conversion/gemma.py`), and for transformers checkpoints the
    `.polyp` file adds 1 when loading (a weight transform of polyp-format.md). In `f32` the sum is
    rounded once, as in Gemma's `f32` code.
  - **Where `weight` is applied in `f16`/`bf16`.** Llama, Mistral, Qwen2 and Phi-3 round the
    normalized `x` to the input dtype before multiplying by `weight`, in the input dtype; Gemma 2
    multiplies in `f32` and rounds once. `nn.rms_norm` computes in `f32` and rounds once (§3.1.8),
    as Gemma does; for the others that differs by at most one rounding (half an ulp of the dtype),
    which the f16/bf16 model tolerances cover. In `f32` all agree.

#### Activations

All take `x`: `C` and return `out`: `C` with `x.shape`. All are differentiable.

| Op | Inputs | Params | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|---|
| `nn.relu` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `F.relu(x)` |
| `nn.leaky_relu` | `x`: `C` | — | `negative_slope: float = 0.01` | `out`: `C` | `x.shape` | yes | `F.leaky_relu(x, negative_slope)` |
| `nn.gelu` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `F.gelu(x)` (exact, erf) |
| `nn.gelu_tanh` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `F.gelu(x, approximate="tanh")` |
| `nn.silu` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `F.silu(x)` |
| `nn.sigmoid` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `torch.sigmoid(x)` |
| `nn.softplus` | `x`: `C` | — | `beta: float = 1.0` (> 0), `threshold: float = 20.0` (> 0) | `out`: `C` | `x.shape` | yes | `F.softplus(x, beta, threshold)` |
| `nn.mish` | `x`: `C` | — | — | `out`: `C` | `x.shape` | yes | `F.mish(x)` |

- NaN propagates through every activation. Infinities follow the formulas: `silu`, `mish`, `gelu`
  and `gelu_tanh` of `-inf` are NaN (`-inf · 0`), as in PyTorch. `gelu(+inf)` is `+inf` (PyTorch's
  `f64` kernel agrees; its `f32` CPU kernel gives NaN).

### 3.4 `transformer` (v1, M3)

The ops of decoder-only LLMs that `core` and `nn` can't express cheaply: rotary position embeddings
and scaled dot-product attention with grouped query heads and a KV cache. Declared as
`"opsets": { "transformer": 1 }`. Not in the catalog until their implementation task (§3); the
rules of §3.1 apply. Both ops are **inference only** (Diff. "no (inference only)", §3.1.11) and
compute in `f32` in every dtype (§3.1.8). `attention` has no params; `rope` has one optional param,
`freq_factors` (§3.4.1).

Checked against transformers 5.24.1 (`LlamaRotaryEmbedding`, `apply_rotary_pos_emb`,
`_compute_linear_scaling_rope_parameters`, `_compute_llama3_parameters`, `repeat_kv`, the eager
attention of Llama and Gemma 2, `masking_utils`), PyTorch 2.15.0's `F.scaled_dot_product_attention`,
and llama.cpp's ggml at commit `75bfc7d` (2026-12-01; `ggml_compute_forward_rope_flt` and
`rotate_pairs` in `ggml/src/ggml-cpu/ops.cpp`, `llama_hparams::is_masked_swa` in
`src/llama-hparams.h`, `llama_model_rope_type` in `src/llama-model.cpp`).

**Layout.** Queries, keys, values and caches are `[batch, heads, seq, head_dim]`, PyTorch's layout
(`F.scaled_dot_product_attention`, transformers' attention). `nn.linear` gives `[batch, seq,
heads · head_dim]`; a graph gets there with existing ops and back the same way (§3.4.3):
`core.reshape` to `[batch, seq, heads, head_dim]`, then `core.transpose` of dims 1 and 2.

| Op | Inputs | Params | Attributes | Outputs | Shape | Diff. | PyTorch |
|---|---|---|---|---|---|---|---|
| `transformer.rope` | `x`: `F`, `[batch, heads, seq, head_dim]`; `positions`: `I`, `[pb, seq]` | `freq_factors?`: `float`, `[rotary_dim / 2]` (only with `scaling: "none"`) | `style: enum` (`rotate_half`, `interleaved`), `theta: float` (> 0), `rotary_dim: int?` (even, 2…`head_dim`; default `head_dim`), `scaling: enum = "none"` (`none`, `linear`, `ntk_by_parts`), `factor: float?`, `low_freq_factor: float?`, `high_freq_factor: float?`, `original_max_position: int?` | `out`: `T` | `x.shape` | no (inference only) | `rope_reference(x, positions, style, theta, rotary_dim, scaling, factor, low_freq_factor, high_freq_factor, original_max_position, freq_factors)`, §3.4.1 |
| `transformer.attention` | `q`: `F`, `[batch, n_heads, seq, head_dim]`; `k`: `T`, `[batch, n_kv_heads, kv_seq, head_dim]`; `v`: `T`, `[batch, n_kv_heads, kv_seq, v_dim]`; `k_cache?`: `F`, `[batch, n_kv_heads, max_ctx, head_dim]`; `v_cache?`: `F`, `[batch, n_kv_heads, max_ctx, v_dim]`; `past?`: `I`, `[1]` | — | `mask: enum` (`none`, `causal`, `sliding`), `window: int?` (≥ 1; with `sliding` only), `scale: float?` (> 0; default `1/sqrt(head_dim)`), `softcap: float?` (> 0) | `out`: `T`; with the cache: `k_cache`, `v_cache`, each the dtype of its input | `out`: `[batch, n_heads, seq, v_dim]`; `k_cache`, `v_cache`: their inputs' shapes | no (inference only) | `attention_reference(q, k, v, mask, window, scale, softcap, past, k_cache, v_cache)`, §3.4.2 |

#### 3.4.1 `transformer.rope`

Rotary position embedding (Su et al., 2021) of the first `rotary_dim` features of each head; the
rest pass through.

**Inputs and attributes.**
- `x` has rank 4. `head_dim` (its last dim) must be a literal: a symbol or expression there is
  `shape_mismatch` on `x`. `rotary_dim` (default `head_dim`) must be an even integer with
  `2 ≤ rotary_dim ≤ head_dim`: a given `rotary_dim` outside that is `invalid_attr`; an odd
  `head_dim` with `rotary_dim` left out is `shape_mismatch` on `x`.
- `positions` has rank 2. Its last dim must be provably equal to `x`'s `seq` (dim 2), else
  `shape_mismatch` on `positions`. Its first dim must be the literal `1` or provably equal to
  `batch` (broadcast over the batch, §3.1.3), else `broadcast_mismatch` on `positions`. Positions are
  **values, not dims**, so one plan serves every position, and the output shape doesn't depend on
  them. A graph builds them from a `past` input with existing ops (§3.4.3), or takes them as a graph
  input.
- **Position values** must satisfy `0 ≤ p ≤ 2^31 − 1`. They are checked before the op runs, like
  indices (§3.1.8): a value outside is `InvalidInput` naming the node, never a panic.
- `style`: `rotate_half` rotates **halves**: feature `j` with feature `j + rotary_dim/2`, for
  `j < rotary_dim/2` (transformers' `rotate_half`; llama.cpp's `GGML_ROPE_TYPE_NEOX`).
  `interleaved` rotates **adjacent pairs**: feature `2i` with `2i + 1` (llama.cpp's
  `GGML_ROPE_TYPE_NORMAL`, mode 0). Both rotate the pair of frequency index `i` by the same angle;
  `interleaved` is `rotate_half` applied to the features reordered as `0, 2, 4, …, 1, 3, 5, …`, and
  back. The style follows the weights, not the architecture: Llama checkpoints in transformers'
  layout use `rotate_half`, while llama.cpp's converter permutes Llama's `q`/`k` projection rows for
  GGUF, so the same model from a GGUF file uses `interleaved` (llama.cpp runs `LLM_ARCH_LLAMA` in
  mode `NORMAL`). Qwen2, Gemma 2 and Phi-3 use `rotate_half` from both sources.
- `theta` is the base (`rope_theta`: `10000` for Llama 2, `500000` for Llama 3). It must be finite.
- `scaling` and its attributes (D7 for M3: `none`, `linear`, `ntk_by_parts`; `ntk`, `yarn` and
  `longrope` are later, §3.5):

  | `scaling` | Required attributes | Others |
  |---|---|---|
  | `none` | — | `factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position` not allowed |
  | `linear` | `factor` (> 0) | the three `ntk_by_parts` attributes not allowed |
  | `ntk_by_parts` | `factor` (> 0), `low_freq_factor` (> 0), `high_freq_factor` (> `low_freq_factor`), `original_max_position` (≥ 1) | — |

  A required attribute that is missing is `missing_attr`; one that isn't allowed, or out of range,
  is `invalid_attr`. Every `float` attribute must be finite.
- **`freq_factors`** (optional param, M3): per-frequency divisors, one per pair, `[rotary_dim / 2]`
  (a literal, since `rotary_dim` is). This is how llama.cpp's GGUF files carry Llama 3.1/3.2's
  `ntk_by_parts` scaling: its converter writes `rope_freqs.weight` (`F32`, the divisors computed
  from the `ntk_by_parts` parameters) and no scaling metadata, and ggml divides each pair's angle by
  its factor (`theta / ff` in `ggml_rope_cache_init`, the freq factors of `ggml_rope_ext`). Rules:
  - Allowed only with `scaling: "none"`: with `linear` or `ntk_by_parts` the node is `invalid_attr`
    on `scaling` (the factors already are a scaling). A param of another shape is `shape_mismatch`.
    It has no fans (§2.4.1) and, like the op, no gradient.
  - **Values** must be finite and `> 0`. They are read **once, as `f32` values**: for a model's
    loaded weights when the weights are loaded ([runtime.md §2](runtime.md#2-weights): the stored
    values widened exactly to `f32`, or dequantized, before the cast to the compute dtype, so an
    `f16` compute dtype doesn't round them), and for params given to a call
    ([runtime.md §3.2](runtime.md#32-params-given-by-the-caller)) before the call's first node runs
    (a given `freq_factors` tensor must be `f32` whatever the compute dtype, so it is never rounded
    to `f16` or `bf16` either). A non-finite or non-positive value is `InvalidInput` naming the
    param, the node and the first bad index, and nothing is uploaded or run.
  - Informative: the factors are `f32` values computed by the converter from an `f32` frequency, so
    `inv_i / freq_factors[i]` matches the `f64` `ntk_by_parts` frequencies of step 2 to about
    `1.9e-7` relative for Llama 3.1-8B's parameters (measured by the op fixture generator, which
    runs the converter's computation in torch `f32`, with its `f32` `pow` modelled as the `f64`
    `pow` rounded once; testing-strategy.md §3.11). That difference belongs to the GGUF file, not to
    the op.

**Frequencies and angles: computed in `f64`, rounded once to `f32`.** With `R = rotary_dim` and
`i = 0 … R/2 − 1`, in IEEE `f64`, in this order:
1. `inv_i = 1 / theta^((2i) / R)` (transformers' `1.0 / (base ** (arange(0, dim, 2) / dim))`).
2. Scaling:
   - `none`: `ω_i = inv_i`, or `ω_i = inv_i / f_i` with the param `freq_factors`, `f_i` its `f32`
     value widened to `f64`.
   - `linear`: `ω_i = inv_i / factor`.
   - `ntk_by_parts`: with `λ_i = 2π / inv_i` (`π` the `f64` nearest),
     `λ_high = original_max_position / high_freq_factor`,
     `λ_low = original_max_position / low_freq_factor` and
     `s_i = (original_max_position / λ_i − low_freq_factor) / (high_freq_factor − low_freq_factor)`:
     `ω_i = inv_i` if `λ_i < λ_high`; `ω_i = inv_i / factor` if `λ_i > λ_low`; otherwise
     `ω_i = (1 − s_i) · inv_i / factor + s_i · inv_i`. The three branches meet continuously at
     `λ_high` (`s = 1`) and `λ_low` (`s = 0`), so the boundary conventions of transformers (strict
     `<` and `>`) and llama.cpp (whose converter writes `1 / ((1 − s)/factor + s)` as per-frequency
     divisors into GGUF's `rope_freqs`) agree. Positions beyond `original_max_position` need no other
     rule: `ntk_by_parts` scaling depends only on the frequency. This is NTK-by-parts interpolation
     (the wavelength ramp of the YaRN paper, without YaRN's attention temperature), which
     transformers calls `rope_type: "llama3"` (`_compute_llama3_parameters`).
3. `φ_{p,i} = p · ω_i`, and `c_{p,i} = cos φ_{p,i}`, `s_{p,i} = sin φ_{p,i}`, each **rounded once to
   `f32`** (round to nearest, ties to even). The result is a table of `f32` values.

`pow`, `cos` and `sin` come from the host platform's `f64` math library (not correctly rounded, but
within about 1 ulp of `f64`, far below the `f32` rounding). `attention_factor` (YaRN's magnitude
scaling) is `1` for all three kinds and has no attribute.

Why `f64` on the host: the references disagree with the exact values, and with each other, by more
than the `f32` tolerance. Measured (transformers 5.24.1, PyTorch 2.15.0, NumPy model of ggml's
`ggml_rope_cache_init`; max absolute error of `cos` and `sin` against exact `f64`, `head_dim` 128):

| Position | transformers (`f32` angle `p · inv`) | ggml (`f32` `θ *= theta_scale`) | `f64`, rounded once to `f32` |
|---|---|---|---|
| 511 | 1.8e-5 | 3.9e-5 | 3.0e-8 |
| 4,095 | 1.4e-4 | 5.0e-4 | 3.0e-8 |
| 8,191 | 4.0e-4 | 9.3e-4 | 3.0e-8 |
| 131,071 | 4.2e-3 | 1.2e-2 | 3.0e-8 |

(`theta` 10000; with Llama 3's `theta` 500000 and `ntk_by_parts` scaling the `f32` errors are of the
same order: 2.0e-4 and 2.9e-4 at 4,095.) An `f32` angle grows its error with the position, from
about position 500 on beyond the `f32` elementwise tolerance; the `f64` table stays at the `f32`
rounding of `cos` and `sin` at every position. On top of that, Vulkan's `cos`/`sin` precision is
only defined for arguments in `[−π, π]` (SPIR-V's `GLSL.std.450` precision rules), and angles reach
`2^31`. The table depends only on the positions and the attributes, so the runtime may compute it
once per call for every node with the same `positions` value and attributes (a read of the positions
to the host, which the range check needs anyway). How the values reach the device is the
implementation's choice; the values are not.

**Rotation, in `f32`.** `x` is converted to `f32` (exact). For each batch row `b`, head and
sequence index `t`, with `p = positions[b or 0, t]`, `c_i = c_{p,i}`, `s_i = s_{p,i}`:

| `style` | Pair of frequency `i` | Result |
|---|---|---|
| `rotate_half` | `a = x[i]`, `b = x[i + R/2]` | `out[i] = a·c_i − b·s_i`, `out[i + R/2] = b·c_i + a·s_i` |
| `interleaved` | `a = x[2i]`, `b = x[2i + 1]` | `out[2i] = a·c_i − b·s_i`, `out[2i + 1] = b·c_i + a·s_i` |

`out[j] = x[j]` for `j ≥ R`, bit-exact: those features are copied, never rounded or recomputed
(a NaN stays a NaN). The rotated features are rounded once to `x`'s dtype. The two
products and the sum are separate `f32` operations, but a device may contract them into an FMA
(ADR-0015, M3-1, M3-2); the tolerance covers it. NaN and infinities in `x` follow IEEE 754 through
the formulas (an infinity times `s_i = 0` is NaN, as in transformers).

**The PyTorch column** is this function, transformers' rotary code evaluated in `f64` with the `f32`
table (`rotate_half` with `rotary_dim < head_dim` is exactly transformers' partial rotary of Phi-3
and `apply_rotary_pos_emb`; checked bit-exact in `f64`):

```python
def rope_reference(x, positions, style, theta, rotary_dim=None, scaling="none", factor=None,
                   low_freq_factor=None, high_freq_factor=None, original_max_position=None,
                   freq_factors=None):
    d = x.shape[-1]; R = rotary_dim or d
    inv = 1.0 / theta ** (torch.arange(0, R, 2, dtype=torch.float64) / R)
    if freq_factors is not None:                                         # only with scaling "none"
        inv = inv / freq_factors.to(torch.float32).to(torch.float64)
    if scaling == "linear":
        inv = inv / factor
    elif scaling == "ntk_by_parts":
        wl = 2 * math.pi / inv
        s = (original_max_position / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
        inv = torch.where(wl < original_max_position / high_freq_factor, inv,
              torch.where(wl > original_max_position / low_freq_factor, inv / factor,
                          (1 - s) * inv / factor + s * inv))
    ang = positions.to(torch.float64)[:, None, :, None] * inv            # [pb, 1, seq, R/2]
    cos = torch.cos(ang).to(torch.float32).to(torch.float64)             # the f32 table
    sin = torch.sin(ang).to(torch.float32).to(torch.float64)
    xr, xp = x.to(torch.float64)[..., :R], x.to(torch.float64)[..., R:]
    a, b = (xr[..., :R // 2], xr[..., R // 2:]) if style == "rotate_half" else (xr[..., 0::2], xr[..., 1::2])
    ra, rb = a * cos - b * sin, b * cos + a * sin
    r = torch.cat([ra, rb], -1) if style == "rotate_half" else torch.stack([ra, rb], -1).flatten(-2)
    return torch.cat([r, xp], -1).to(x.dtype)
```

#### 3.4.2 `transformer.attention`

Scaled dot-product attention with grouped query heads, an optional KV cache and the masks of the
M3 model families.

**Shapes.** All inputs but `past` have rank 4 (`rank_mismatch` otherwise). Dims that must agree are
provably equal (§2.3.3), and dims that must be literals are literals; either failure is
`shape_mismatch` naming the input and the dim:
- `batch` (dim 0) of every input but `past`.
- `n_heads` (dim 1 of `q`) and `n_kv_heads` (dim 1 of `k`, `v` and the caches) are literals, and
  `n_kv_heads` divides `n_heads` (`shape_mismatch` naming both). `n_kv_heads = n_heads` is
  multi-head attention, `1 < n_kv_heads < n_heads` grouped-query attention, `n_kv_heads = 1`
  multi-query attention. There are no `n_heads`/`n_kv_heads` attributes: the shapes carry them,
  and an attribute could only repeat them or contradict them.
- `head_dim` (dim 3 of `q`, `k`, `k_cache`) and `v_dim` (dim 3 of `v`, `v_cache`) are literals. A
  symbol or expression in `n_heads` (dim 1 of `q`), `n_kv_heads` (dim 1 of `k`), `head_dim` (dim 3
  of `q`) or `v_dim` (dim 3 of `v`) is `shape_mismatch` on that input; the other inputs' copies of
  these dims must be provably equal to them.
- **Without the cache**, `k` and `v` have the same `kv_seq` (dim 2). With `mask` `causal` or
  `sliding`, `kv_seq` must be provably equal to `seq`; with `none` it may differ, which is
  cross-attention (keys and values from another input, for example an encoder's output).
- **With the cache**, `k_cache`, `v_cache` and `past` are all given (one or two of them alone is
  `missing_input` naming the absent ones), and `k`, `v` are the new tokens' keys and values:
  `kv_seq` is provably equal to `seq`. `max_ctx` (dim 2 of the caches) is any dim, provably equal
  between the two caches. The caches are KV cache state entries (below).
- `past` is `I` with shape `[1]` (literal). Any other shape, another rank included, is
  `shape_mismatch` on `past`.

**Attributes.** `mask` is required: a forgotten causal mask would give a valid graph with wrong
results. `window` is required with `sliding` (`missing_attr`) and not allowed otherwise
(`invalid_attr`). `scale` defaults to `1/sqrt(head_dim)`, computed in `f64`; `scale` and
`softcap` are finite and rounded once to `f32` (Gemma 2 sets `scale` to
`query_pre_attn_scalar^-0.5` and `softcap` to `attn_logit_softcapping`).

**Semantics.** With `g = n_heads / n_kv_heads`, query head `h` uses key/value head `⌊h / g⌋`
(consecutive query heads share a key/value head: transformers' `repeat_kv`, PyTorch's
`enable_gqa`, ggml's broadcast in `ggml_mul_mat`). Implementations must not copy the keys and
values per query head (§3.4.3 says how a composed implementation avoids it).

1. **Keys and values.** Without the cache: `K = k`, `V = v`, `L = kv_seq`, and query row `i` has
   the index `t_i = i`. With the cache, the node first writes the new tokens:
   `k_cache[:, :, past + i, :] = k[:, :, i, :]` for `0 ≤ i < seq`, each value rounded once to the
   cache's dtype (§3.1.2), and the same for `v` into `v_cache`. Then `K = k_cache[:, :, 0:L]`,
   `V = v_cache[:, :, 0:L]` with `L = past + seq`, and `t_i = past + i`. Keys and values are read
   back from the cache after the write, so the new tokens' own keys and values are also used at
   the cache's precision, as llama.cpp does.
2. **Allowed keys.** Key `j < L` is allowed for row `i` when:
   - `none`: always;
   - `causal`: `j ≤ t_i`;
   - `sliding`: `j ≤ t_i` and `t_i − j < window`, so each row attends to at most `window` keys,
     itself included. This is the convention of transformers 5.24.1 (`sliding_window_overlay`:
     `kv_idx > q_idx − sliding_window`) and of llama.cpp (`is_masked_swa`, `LLAMA_SWA_TYPE_STANDARD`:
     masked if `p1 − p0 ≥ n_swa`); they agree (Mistral's `sliding_window` and Gemma 2's
     `sliding_window` are this `window`). Older code that attended `window + 1` keys is not the
     reference.
   With `causal` and `sliding`, key `t_i` itself is always allowed (`t_i < L`), and with `none`,
   `L ≥ 1`: **no row has every key masked**, so the masked-softmax corner case of PyTorch (a row of
   `−inf` gives NaN) can't occur. Explicit mask inputs, which could mask a whole row, are later
   (§3.5).
3. **Scores, in `f32`.** `q`, `K` and `V` are converted to `f32` (exact). For each allowed `(i, j)`
   and head `h`: `z = scale · (q_h,i · K_⌊h/g⌋,j)`; with `softcap`, `z = softcap · tanh(z / softcap)`
   (Gemma 2's order: scale, then softcap, then the mask).
4. **Softmax and output, in `f32`.** `p_ij = exp(z_ij − m_i) / Σ_j' exp(z_ij' − m_i)` over the allowed
   keys (`m_i` the largest allowed score; disallowed keys have `p = 0`), and
   `out_h,i = Σ_j p_ij · V_⌊h/g⌋,j`, rounded once to `T`.

**Numerics.** All of steps 3–4 are `f32` whatever the dtypes of the inputs and caches (owner
decision: attention computes in `f32`, PR 131). The summation order of the dot products and of the
weighted sum is not specified (the tolerance is testing-strategy.md §2's attention row). With finite
inputs the result is as above. A row whose query, or one of its allowed keys or values, holds a NaN
or an infinity gives NaN in that row (an infinite score included); whether a non-finite value in a
key or value that is **not** allowed affects a row is unspecified (PyTorch's additive masks and
`P · V` products let it through, a `where`-mask doesn't), but it never panics. A finite value
beyond the cache dtype's range becomes `±inf` when written (§3.1.2).

**The cache write and `past`.**
- The node writes only cache positions `[past, past + seq)` and reads only `[0, past + seq)`.
  Positions `≥ past + seq` keep whatever they held and are never read, so their content (zeros,
  older tokens, or tokens of a failed call) can't affect a result.
- `past` must satisfy `0 ≤ past` and `past + seq ≤ max_ctx`, else **`InvalidInput` naming the node,
  `past`, `seq` and `max_ctx`**, raised before the node writes anything. When `past` is a graph
  input (the usual case, §3.4.3), the runtime reads it and checks every attention node that uses it
  before the first node of the call runs ([runtime.md §3](runtime.md#3-calls)), so nothing runs.
  Otherwise the check runs when the node runs.
- Several attention nodes may share one `past` value (every layer of a model does); the runtime
  reads it once per call.
- `batch > 1` shares one `past` for every row. Per-row positions in the cache are later (§3.5).

**KV cache entries.** `k_cache` and `v_cache` must each be a state entry (§2.5) of the node's scope
(the root, or the `repeat` body the node is in), and two different entries. For each, the scope's
`state_updates` must update that entry with exactly this node's port of the same name
(`"layers.{i}.k": "attn:k_cache"` in a body), and the entry and the port may have **no other use**:
no other node, output or update reads the entry or the port. A graph that breaks any of these is
`invalid_kv_cache` on the node (§4.2). This makes the in-place write unobservable: the only reader of
the old value is the node that overwrites it, so the runtime updates the cache in place, without a
copy per token, and §2.5's rule (readers see the start-of-call value, updates take effect for the next
call) still holds. The cache ports exist only when the cache inputs are given; a reference to them
otherwise is `unknown_reference`.

**Implementation (M3).** Composed of `DynTensor` ops (owner decision, PR 131): the cache write,
`matmul`, scale, `tanh`, a mask by `where`, `softmax`, `matmul`, with the query heads grouped per
key/value head (below) so keys and values aren't copied. A fused kernel is later performance work and
must give the same results within the tolerance; it doesn't change the op's semantics.

**The PyTorch column** is this function (transformers' eager attention with `repeat_kv`, Gemma 2's
softcap and `masking_utils`' masks, in `f64`; equal to `F.scaled_dot_product_attention(q, K, V,
attn_mask=allowed, scale=scale, enable_gqa=True)` without softcap, checked to 4e-16):

```python
def attention_reference(q, k, v, mask, window=None, scale=None, softcap=None,
                        past=None, k_cache=None, v_cache=None):
    s = q.shape[2]
    scale = q.shape[3] ** -0.5 if scale is None else scale
    if k_cache is not None:
        k_cache, v_cache = k_cache.clone(), v_cache.clone()
        k_cache[:, :, past:past + s] = k.to(k_cache.dtype)       # rounded to the cache dtype
        v_cache[:, :, past:past + s] = v.to(v_cache.dtype)
        K, V, t = k_cache[:, :, :past + s], v_cache[:, :, :past + s], past + torch.arange(s)
    else:
        K, V, t = k, v, torch.arange(s)
    g = q.shape[1] // K.shape[1]
    K = K.to(torch.float64).repeat_interleave(g, dim=1)
    V = V.to(torch.float64).repeat_interleave(g, dim=1)
    z = (q.to(torch.float64) @ K.transpose(-1, -2)) * scale
    if softcap is not None:
        z = softcap * torch.tanh(z / softcap)
    j = torch.arange(K.shape[2])
    allowed = torch.ones(s, K.shape[2], dtype=torch.bool)
    if mask in ("causal", "sliding"):
        allowed = j[None, :] <= t[:, None]
    if mask == "sliding":
        allowed &= (t[:, None] - j[None, :]) < window
    out = torch.softmax(z.masked_fill(~allowed, float("-inf")), -1) @ V
    return out.to(q.dtype), k_cache, v_cache                   # the cache ports: k_cache, v_cache
```

#### 3.4.3 Building transformer blocks from these ops

Informative, for `.polyp` authors (polyp-format.md) and tests; every op used here exists.

- **Projections to heads.** `q = nn.linear(x)` `[batch, seq, n_heads · head_dim]` →
  `core.reshape` `["batch", "seq", n_heads, head_dim]` → `core.transpose` (`dim0: 1`, `dim1: 2`) →
  `[batch, n_heads, seq, head_dim]`; the same for `k` and `v` with `n_kv_heads`. Fused projections
  (Phi-3's `qkv_proj`, `gate_up_proj`) are one `nn.linear` and a `core.split` on the last dim.
  Qwen2's `q`/`k`/`v` biases are `nn.linear`'s `bias`.
- **Back.** `out` → `core.transpose` (1, 2) → `core.reshape` `["batch", "seq", n_heads · v_dim]` →
  `nn.linear` (`o_proj`).
- **Positions from `past`.** `past` is a graph input `{ "dtype": "i64", "shape": [1] }` (`i32` on
  devices without `i64`). `core.arange` (`end: "seq"`) → `core.add` with `past` (broadcast) →
  `core.unsqueeze` (`dim: 0`) gives `positions` `[1, seq]`. `rope` runs on `q` and `k` after the
  transpose, before `attention`.
- **Grouped queries without copies.** A composed implementation reshapes `q` `[b, n_heads, s, d]`
  to `[b, n_kv_heads, g · s, d]` (consecutive heads share a key/value head), so one batched
  `matmul` with `K` `[b, n_kv_heads, L, d]` covers the whole group; the causal index of row `r` of a
  group is `t_(r mod s)`. This is how the spike computed GQA (PR 131, question 6).
- **Gated MLPs are composed** (no `swiglu`/`geglu` op): Llama, Mistral and Qwen2's
  `down(silu(gate(x)) · up(x))` is `nn.linear` ×2, `nn.silu`, `core.mul`, `nn.linear`; Phi-3's
  fused `gate_up_proj` adds a `core.split`; Gemma 2's `gelu_pytorch_tanh` is `nn.gelu_tanh`. No
  weight layout needs a fused op (a fused weight is split by `core.split`; GGUF stores `gate` and
  `up` separately, except Phi-3's, whose `ffn_up` is the fused `gate_up_proj`), and the fused op would only save one intermediate tensor per layer, which is
  performance work for later.
- **Last-position logits.** For generation only the last position's logits are needed: `core.slice`
  (`dim: 1`, `start: -1`) on the hidden states `[batch, seq, hidden]` gives `[batch, 1, hidden]` for
  any `seq` (checked against `polypous-ir`'s inference: the negative literal counts from the end,
  §3.2), before the final norm and the output projection, so the vocabulary-sized matmul runs on one
  row.
- **Gemma 2's final logit softcap** (`final_logit_softcapping`) is `core.div`, `core.tanh`,
  `core.mul` with `[1]` constants.
- **The KV cache** of each layer is two body state entries of the `repeat`, shaped
  `["batch", n_kv_heads, "max_ctx", head_dim]` with dtype `f16` (the default, PR 131) or `float`,
  updated by the attention node's ports.

### 3.5 Planned ops

Not in the catalog. A graph that uses them fails validation with `unknown_op`.

- `core`: `pad` modes `reflect`, `replicate` and `circular`; integer division and remainder;
  reading a param as a value (for example a learned position embedding added with `core.add`);
  `any`/`all`.
- `nn` (M2 or later, as needed): `conv_transpose2d`, `upsample_nearest`, `upsample_bilinear`.

#### `transformer` (later than §3.4)

- `rope`: `scaling` kinds `ntk`, `yarn` (with its magnitude scaling) and Phi-3's `longrope` (D7 for
  M3); multi-section RoPE (Qwen2-VL's `mrope`) when a vision model needs it.
- `attention`: an explicit mask input (`B` or additive `F`, for padded batches and encoder padding),
  which brings back the fully masked row and its rule; per-row `past` for batched generation;
  ALiBi; cached cross-attention keys and values (Whisper, M5: cross-attention without a cache is
  §3.4's `mask: "none"`); a sliding window that alternates between the iterations of one `repeat`.
  Gemma 2 alternates sliding and global layers; in M3 it fits a `repeat` whose body holds two
  layers (one `sliding`, one `causal`), with the `.polyp` weight map naming the file's layers `2i`
  and `2i + 1` (polyp-format.md decides).
- Gradients of `rope` and `attention` (D8: none in M3).
- `swiglu`, `geglu`: fused gated activations, only if profiling shows the composed form
  (§3.4.3) costs too much; they would add no semantics.
- `moe`: router + experts.

#### `audio` / `diffusion` (M5–M6)

Added as needed (for example `group_norm` with SiLU fusions, `timestep_embedding`). Preprocessing
such as mel spectrograms is **not** a graph op. It is a pipeline component.

## 4. Validation

Validation runs on load and on every edit through the builder API. Each error has a stable
`code`, a `message`, and a location (`node_id`, optional `input`/`param`/`attr` name, JSON pointer).
Errors are collected (not fail-fast), so a builder can show all problems at once. Errors that make
later checks meaningless (a JSON syntax error, a resource limit) stop validation early.

### 4.1 Checks

1. The document is within the JSON limits (§4.3) and parses.
2. Format and opset versions are supported (otherwise migrate or reject).
3. Names are valid and unique; every reference resolves; the graph is acyclic.
4. Each op exists in the declared opset version; required inputs, params and attrs are present and
   typed; no unknown fields.
5. Dims are declared and well-formed (§2.3).
6. Dtype inference succeeds (§3.1.2).
7. Symbolic shape inference succeeds, and incompatible dims produce an error on the offending node.
8. Every state update and every `repeat` carry has a matching dtype and shape.
9. The resource limits of §4.3 hold.

### 4.2 Error codes

Codes are stable `snake_case` strings. New codes may be added; existing ones keep their meaning.

| Code | Raised when |
|---|---|
| `invalid_json` | The document isn't valid UTF-8 JSON, a field has the wrong JSON type (including a single reference for a variadic input, or an array for a non-variadic one), or an object has a duplicate key (anywhere, `meta` included; JSON parsers disagree on which value wins) |
| `document_too_large` | The document exceeds the size limit or the JSON value limit (§4.3) |
| `json_too_deep` | JSON nesting exceeds the depth limit |
| `string_too_long` | A JSON string exceeds its length limit |
| `unsupported_format` | `format` isn't `polypous.graph`, or `format_version` is unknown |
| `unsupported_opset` | An opset in `opsets` is unknown or its version isn't supported |
| `unknown_field` | A field that the schema doesn't define (except inside `meta`) |
| `missing_field` | A required field is missing (for example a node's `op`, a param's `shape`) |
| `invalid_value` | A field has a value outside its allowed set (a bad dtype name, `float` where it isn't allowed, an unknown `init` kind, an `init` value that isn't finite or usable (§2.4), `min`/`max` of a dim, an empty shape, a literal dim above 2^32, an expression where §2.3 allows only literals or plain symbols, no `outputs`), or a list exceeds its §4.3 limit (`dims`, inputs, outputs, state entries, the references of a variadic input: 1–1,024) |
| `invalid_name` | A name or id breaks the naming rules (§2.1, §2.3.1) |
| `duplicate_name` | Two values, params, dims, state entries or outputs share a name |
| `unknown_reference` | A reference to an undeclared value, port, param, state entry or dim symbol (a shape entry that is a plain symbol; an undeclared symbol inside a longer expression is `invalid_dim_expr`) |
| `ambiguous_output` | A bare node id refers to a node without an `out` port |
| `cycle` | The nodes form a cycle |
| `unknown_op` | The op isn't in the catalog of the declared opset version, or its opset isn't declared |
| `unsupported_in_version` | A feature that this version specifies but doesn't implement: `functions`, `call`, non-`float` params |
| `missing_input` / `missing_param` / `missing_attr` | A required op input, param or attribute is absent (reported at the node, with the input, param or attribute as the item) |
| `unknown_input` / `unknown_param` / `unknown_attr` | The op defines no input, param or attribute of that name |
| `invalid_attr` | An attribute has the wrong type, is out of range, has a wrong list length, or is an invalid axis (§3.1.4, §3.1.7) |
| `unsupported_dtype` | An input's or param's dtype is outside the op's allowed class |
| `dtype_mismatch` | Inputs or params that must have the same dtype don't (§3.1.2) |
| `rank_mismatch` | An input or param has a rank the op doesn't allow |
| `rank_too_large` | A declared or inferred rank exceeds 6 |
| `shape_mismatch` | Dims that must be equal are not provably equal (§2.3.3), a literal bound is out of range, or a dim that an op requires to be a literal isn't one (`transformer.rope`'s `head_dim`, `transformer.attention`'s head counts and head dims, §3.4); also `transformer.attention`'s `past` not of shape `[1]` |
| `broadcast_mismatch` | Two dims can't be broadcast (§3.1.3) |
| `invalid_dim_expr` | A dim expression doesn't parse, uses an undeclared symbol, divides by a non-literal or non-positive value, or exceeds the expression limits (§2.3.5) |
| `dim_overflow` | `i64` overflow while normalizing a dim expression |
| `nonpositive_dim` | A literal or literal-folded dim is ≤ 0 |
| `unbound_dim` | A used symbol doesn't appear as a plain dim in any input or state shape |
| `state_update_mismatch` | A state update has a different dtype or not provably the same shape, or updates an entry twice |
| `repeat_carry_mismatch` | `carry` and `carry_out` have different keys, or a carry's dtype or shape differs between them |
| `invalid_repeat` | `count` is out of range, `carry` is empty, or a body with state has a `state_prefix` without `{i}` |
| `too_many_nodes` | More than 1,000,000 nodes, or more than 4,000,000 param bindings, after expanding repeats |
| `repeat_too_deep` | `repeat` nesting exceeds 8 levels |
| `invalid_init` | A fan-based `init` kind (`kaiming_*`, `xavier_*`) on a param that no node uses, that a node uses in a role without fans, or whose uses give different fans (§2.4.1). The message says which, and names the node and role |
| `too_many_elements` | A param's or constant's element count, or the total param element count, doesn't fit in `u64` or exceeds its limit |
| `invalid_kv_cache` | A `k_cache` or `v_cache` input of `transformer.attention` isn't a state entry of the node's scope, both name the same entry, the entry isn't updated by this node's port of the same name, or the entry or that port has another use (§3.4.2, "KV cache entries") |

### 4.3 Resource limits

Graph documents are untrusted. Each limit is checked before the memory it protects is allocated.

| Limit | Value |
|---|---|
| Document size | ≤ 64 MiB |
| JSON nesting depth (arrays and objects, including `meta`) | ≤ 128 |
| JSON values (scalars, arrays and objects, including `meta`; object keys don't count) | ≤ 4,000,000 (`document_too_large`), counted before parsing |
| Names, ids, dim symbols | §2.1, §2.3.1 (≤ 256 bytes) |
| Dim expressions | §2.3.5 (≤ 256 bytes, depth 16, 64 terms, degree 8) |
| Any other JSON string (enum values, `meta` content) | ≤ 64 KiB |
| Rank of any value, param or state entry | 1–6 |
| Nodes after expanding repeats | ≤ 1,000,000, computed from counts before expanding |
| Param bindings after expanding repeats (node `params` entries × iterations) | ≤ 4,000,000, computed from counts before expanding |
| `repeat` nesting | ≤ 8 levels |
| `repeat` `count` | 1–65,536 |
| Declared `dims` symbols | ≤ 256 |
| Graph inputs, outputs, state entries | ≤ 4,096 each; state entries counted after expanding repeats |
| `core.concat` inputs, `core.split` outputs | ≤ 1,024 |
| `core.constant` elements | ≤ 65,536 |
| Literal dims | ≤ 2^32 |
| Total declared param elements | fits in `u64` (checked arithmetic) |

The value limit bounds the memory of the parsed document: without it, a 64 MiB document of tiny
values (`[0,0,…]`) parses into a tree of about 1 GiB. Builder and `.polyp`-generated graphs are far
below it (repeats keep big models small; a maximal `core.constant` is 65,536 values).

The param binding limit bounds the work of checking that every iteration's params exist (§2.6):
no M1 op has more than 4 params, so a graph within the node limit is within it too.

The repeat nesting limit is 8 (the earlier draft said 64) because each nesting level costs about four
JSON levels, and real models nest at most twice.

### 4.4 Runtime errors

These are not validation codes; the runtime raises them as `polypous::Error` kinds (the full list
of runtime errors, with weight loading and cancellation, is [runtime.md §5](runtime.md#5-errors)):

| Kind | When |
|---|---|
| `InvalidInput` | A binding check of §2.3.4 fails (missing or extra input, wrong dtype or rank, inconsistent symbol, out of `min`/`max`, an inferred dim < 1, overflow), an index is out of range (§3.1.8), a training-mode `nn.batch_norm` has one value per channel (§3.3), a `transformer.rope` position is outside `[0, 2^31 − 1]` or a `freq_factors` value is not finite and `> 0` (§3.4.1), or a `transformer.attention` `past` is negative or `past + seq` exceeds the cache's `max_ctx` (§3.4.2). Each names the node |
| `UnsupportedOperation` | The device doesn't support a dtype or (op, dtype) pair of the graph, or the compute dtype (§2.2); or a training-mode call has a compute dtype other than `f32`, or a running statistic with more than one use ([runtime.md §3.1](runtime.md#31-mode)); or a training-mode call, or a call with tracked params or inputs, has an inference-only op (§3.1.11) |

Session failures (state symbols, a `past` beyond what the session holds, a session that needs a
reset) are in [runtime.md §7](runtime.md#7-sessions).

## 5. Versioning and migration

- `format_version` covers document structure; `opsets` cover op semantics.
- `polypous-ir` can read any older version and migrates it in memory. Saving writes the current version.
- Removing or changing an op's semantics requires a new opset version. The old version stays
  supported, through migration or a legacy implementation, for at least one major Polypous release.
- Unknown top-level or node fields are **errors** (catches typos). The exception is `meta`, which is free-form.

## 6. Serialization

- Canonical form: UTF-8 JSON, keys in a stable order, so diffs are readable:
  - Fields defined by the schema are written in schema order, as in the §2 example: graph
    `format`, `format_version`, `opsets`, `name`, `meta`, `dims`, `inputs`, `outputs`, `params`,
    `state`, `nodes`, `state_updates`; nodes `id`, `op`, `count`, `carry`, `body`, `inputs`,
    `params`, `attrs`, `meta`; bodies `params_prefix`, `state_prefix`, `state`, `nodes`,
    `state_updates`, `carry_out`; inputs, params and state entries `name`, `dtype`, `shape`, `init`,
    `trainable`, `meta`; outputs `name`, `value`, `meta`; `init` objects `kind` first; `dims`
    entries `min`, `max`.
  - Maps keyed by names (`opsets`, `dims`, node `inputs`, `params` and `attrs`, `carry`,
    `carry_out`, `state_updates`) keep the order they were written or built in. `meta` and
    attribute values are written exactly as stored, key order included.
  - Optional fields are written only if present; optional lists and maps only if non-empty.
    Values are written as written (`"float"` stays `"float"`, dims stay literal or string).
  - Layout: two-space indentation, one object member per line; arrays that contain only scalars on
    one line (`[128, 784]`); a trailing newline. Integers are written exactly; other numbers in
    the shortest form that parses back to the same `f64`.
  - load → save → load gives the same graph, and save → load → save the same bytes.
- A trained or exported model is `model.graph.json` + `model.safetensors` (param names = graph
  param names). A bundled single-file container may be added later.

## 7. Open questions

- Explicit control flow (`if`, `while`) inside graphs. v1: no. Loops live in pipelines.
- A binary encoding for huge graphs. Probably unnecessary because `repeat` keeps graphs small.
