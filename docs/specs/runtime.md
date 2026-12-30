# Spec: Runtime (graph interpreter)

**Status:** Binding for M1: §1–§6. Binding for M2 (training): the call's mode (§3.1), params given by
the caller (§3.2), the running-statistics updates (§3.3) and their rows in §5. Binding for M3:
quantized and mapped weights (§2), the `past` checks of a call (§3 step 5), inference-only ops
(§3.1, §3.2), sessions and KV caches (§7) and their rows in §5. Placement across devices and
streaming (M4) extend it later. Parameter initialization is not
the runtime's job: graph-ir.md §2.4.1 defines the values and the trainer applies them
([training.md](training.md)). **Crate:** `polypous-runtime`

The interpreter runs a validated graph ([graph-ir.md](graph-ir.md)) on **one device**. graph-ir.md
is the source for what a graph means (dtypes, shapes, state, `repeat`, op semantics); this spec says
how the runtime prepares and executes it: the plan, weight loading, the call contract and the
errors. It is binding for the facade (#45) and the M1 exit check (#47).

`polypous-runtime` maps IR nodes onto `polypous-backend`'s `DynTensor` ops. No Burn type appears in
its API or its code ([ADR-0007](../adr/0007-burn-version-pinning.md)).

## 1. Plan

A **plan** is a graph compiled for one device and one compute dtype (graph-ir.md §2.2), the
default being `f32`. Building it:

1. **Validates** the graph with that compute dtype (`Graph::analyze`). A graph with validation
   errors gives `InvalidGraph` with the full report.
2. **Checks the device** (graph-ir.md §2.2, "Device support"): the compute dtype, then every graph
   input and state entry, then every output port of every node (depth-first, body nodes included)
   in document order. Each dtype must be one the device supports (`DynTensor::device_supports`).
   The first failure is `UnsupportedOperation` naming the value or node (with its `repeat` path),
   the op, the dtype and the device. Every op input is the output of a node, a graph input or a
   state entry, and params have the compute dtype, so this covers the (op, dtype) pairs of the
   graph: the backend has no per-op dtype table in M1, and an op exists for every dtype a device
   supports. An op that needs a dtype internally that the device lacks (`core.arange` builds
   float values above `i32::MAX` through `i64`) reports it when it runs; that error has the same
   kind and names the node (§5).
3. **Orders** each scope (the root and each `repeat` body) topologically. Validation guarantees a
   DAG; the runtime still detects a cycle and returns an `Internal` error instead of looping or
   panicking. Ties keep document order. A `repeat` node runs after every node of the enclosing
   scope that its carries or any node of its body (at any depth) reference.
4. **Computes value lifetimes** per scope. A value is *owned* by the scope that defines it: graph
   inputs, root state entries and root nodes by the root; carry names, body state entries and body
   nodes by their body. The last use of an owned value is the last step of its scope that reads it;
   a `repeat` step reads every value of the enclosing scope that its carries or its body reference,
   so those values live until the whole `repeat` has finished. After each step, the values whose
   last use it was are dropped; a value that is never read is dropped right after the step that
   produced it (an input: before the first step). Graph outputs and root state updates stay alive
   until the call returns; carry-out and body state update values until the end of the iteration.
   Inside a body this happens per iteration, and at the end of every iteration every value the body
   owns is dropped, so intermediates don't accumulate across iterations.
   An op input whose last use is this step is moved into the op rather than copied.

A plan is immutable and is built once; it doesn't hold weights.

## 2. Weights

A **model** is a plan with its params loaded. The weights come from one of two sources:
- **A safetensors file** or a sharded checkpoint (`*.safetensors.index.json`) whose tensor names are
  the graph's param names (M1), read through `polypous-formats` ([formats.md](formats.md) §1).
- **A resolved weight map** (M3), which the `.polyp` layer builds from a `.polyp` file's weight map
  and the files it names ([polyp-format.md](polyp-format.md); safetensors or GGUF,
  [formats.md](formats.md)). For every graph param it gives the source tensor: its file, its name in
  the file, its storage dtype, its stored shape (in the graph's dim order: GGUF's reversed `ne` order
  is undone by the reader), the byte range of its data, and an optional host transform that
  polyp-format.md defines (for example Gemma's `1 + w`). The runtime doesn't parse `.polyp` files and
  doesn't rename tensors; tensors of a file that the map doesn't name are not loaded and not an
  error (a tensor the definition ignores, polyp-format.md §10.5). **Views are not host
  transforms:** the `.polyp` layer resolves a rule's leading views (a `split` along dim 0, a
  `reshape` that keeps the last dim; [polyp-format.md §10.4](polyp-format.md#104-quantized-tensors-views-and-host-transforms))
  into the entry's shape and byte range, so the runtime sees an ordinary tensor of that shape at
  that range, and a quantized tensor with only views stays quantized. Only the rest of the rule's
  transforms reach the runtime, as the host transform.

Every file has had its whole header validated by its reader before the runtime sees it. The weight
files and the map are untrusted.

1. **Strict match.** The source must give exactly the graph's declared param names (graph-ir.md
   §2.4): for a safetensors source its tensor names, for a weight map its entries. A declared param
   that the source lacks is `MissingWeight`, a tensor or entry that no param declares is
   `ExtraWeight` (both name the tensor). Declared but unused params must be present and are checked
   like the others, but not uploaded.
2. **Storage dtype.** Every param tensor must be stored as one of:
   - `F32`, `F16` or `BF16`;
   - a **native quantized format** (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`; graph-ir.md §2.2,
     [quantization.md §1](quantization.md#1-scope));
   - another GGUF type that has a **dequantize-on-load fallback** (owner decision D5 for M3: every
     type `gguf-py` can dequantize; [formats.md](formats.md) lists them).

   Another float or quantized storage (`F64`, `F8_*`, a GGUF type without a fallback) is
   `UnsupportedWeightDtype` naming the tensor and its type; a non-float tensor (`I64`, `BOOL`, GGUF
   `I32`, …) is `WeightDtype`.
3. **Shape.** The stored shape must equal the declared shape exactly (no broadcasting, no
   squeezing): `WeightShape` naming the tensor, the declared and the stored shape. A quantized tensor
   also needs a last dim (row length) that is a multiple of its format's block size (32 for `Q8_0`,
   256 for the `_K` formats, the GGUF type's own block size for a fallback type), else `WeightShape`
   naming the tensor, its format and the row length. With a host transform (a weight map's), the
   shape compared with the declared one is the transform's output shape for the entry's shape
   (after its views), and the block-size check uses the stored row length, before the transform.
4. **Checks before allocation.** Steps 1–3 run for every tensor, using only header metadata,
   before any tensor data is read or uploaded. Then, still before reading data, for each tensor:
   - a weight map's entry must fit its file: the entry's tensor exists in the file with the
     entry's storage dtype, and its byte range lies inside that tensor's data and starts on an
     element (float) or row (quantized) boundary; otherwise `InvalidInput` naming the tensor and
     the file (the map is malformed);
   - its element count and byte sizes are computed with checked arithmetic: the stored size (for a
     quantized format, `rows · (row length / block size) · block bytes`), and the size of what will
     be uploaded (the compute dtype, or the block bytes rounded up to whole `i32` words for a tensor
     that stays quantized). The stored size must equal the length of its byte range
     (`InvalidInput` otherwise: the file is malformed);
   - **the device's largest buffer**: a tensor that stays quantized is split into row chunks, each
     strictly below the device's largest buffer ([ADR-0015](../adr/0015-quantized-blocks-on-device.md)
     decision 4; one row that doesn't fit is an error). Every other tensor (a float param, a
     dequantized one) must itself be strictly below it. Otherwise `WeightTooLarge` naming the
     tensor, its size and the device's limit: CubeCL reports a too-large allocation only at the next
     read, so it must never be attempted (spike of #129, question 4). A tensor uploaded as `f32`
     and cast on the device (an `F16`/`BF16` param widened on the host, or a dequantized one, with
     another compute dtype; step 5) allocates that `f32` staging tensor too, so it must also be
     strictly below the largest buffer (`WeightTooLarge` likewise);
   - host buffers are reserved fallibly; a failed reservation is `OutOfMemory` naming the tensor.
5. **Upload.** Each param is uploaded once, in the form its uses need (graph-ir.md §2.2):
   - **Quantized, kept quantized**: a native-format param without a host transform whose every use
     (after expanding repeats) is the `weight` of `nn.linear` or `nn.embedding`. Its block bytes go to the device unchanged, as
     `i32` `DynTensor` words in row chunks (ADR-0015 decision 1), in CubeCL's persistent pool on GPU
     devices (decision 5; owner decision of 2026-12-01). On the CPU the blocks stay in host memory
     (a `flex` tensor, read in place by the CPU kernels). Tied params (embedding and output
     projection) are one upload used by both ops.
   - **Dequantized when loading**: a native-format param with any other use, and every param of a
     fallback type. The host dequantizes it to `f32` with the format's reference formula (bit-exact,
     quantization.md §6; for a fallback type gguf-py 0.19.0's, quantization.md §2.6) and loads it
     like an `F32` param: cast once to the compute dtype as below, with no `f16` step
     (quantization.md §1), for fallback and native-format params alike. The extra memory is logged
     as a warning naming the tensor.
   - **Float** (`F32`, `F16`, `BF16`, and the dequantized params above): cast once. A param stored
     in the compute dtype is uploaded as it is. Otherwise `F16`/`BF16` data is widened to `f32` on
     the host (exact), uploaded, and cast on the device to the compute dtype, so every value is
     rounded once (round to nearest, ties to even). The device never needs the storage dtype.
   - A host transform of the weight map runs on the host before the cast, on the `f32` values. A
     native-format param with a transform is dequantized when loading, like one with another use:
     a transform can't run on blocks.
6. **Expansion and tying.** Body param references expand to `params_prefix(i) + n` with the
   prefixes of nested repeats concatenated, outer first (graph-ir.md §2.6). Each graph param is
   loaded once, however many nodes or iterations use it.
7. **Rope frequency factors (M3).** A param used as `freq_factors` of `transformer.rope`
   (graph-ir.md §3.4.1) is read once as `f32` values on the host, from the stored values widened
   exactly (or dequantized), before the cast of step 5, and every value must be finite and `> 0`;
   otherwise `InvalidInput` naming the param, a node using it and the first bad index, before the
   param is uploaded. The `f32` values are kept with the model for the frequency tables, and the
   param is uploaded as `f32` whatever the compute dtype, without the cast of step 5 (the op reads
   it as `f32` values, as for a given one, §3.2).
8. **Progress and cancellation (M3).** Loading takes an optional per-param callback and an optional
   cancellation token. Steps 1–4 (metadata only) run first. Then the params are uploaded one at a
   time in declaration order: the token is checked before each param (and a set token stops the
   load with `Cancelled`, freeing every tensor uploaded so far), and after each param is uploaded
   the callback gets the param's name, its index, the param count, the bytes uploaded so far and
   the total bytes (the upload sizes of step 4; a declared but unused param counts with 0 bytes).
   A call without a callback or token behaves as in M1. The facade turns the callback into its
   `weights_progress` load events ([public-api.md §1.5](public-api.md#15-pretrained-models-and-text-generation-m3)).
9. **Deferred device errors (M3, #240; owner decision P2 of #239/#240).** CubeCL reports a failed
   device allocation only at the next read or buffer check of the buffer
   ([upstream-findings.md](../upstream-findings.md) M3-4), so an upload that ran out of memory
   would otherwise succeed and fail a later call. After each param's upload (all its row chunks, or
   its float tensor after the cast), before the progress callback, the runtime checks that param's
   buffers: one device sync (`DynTensor::check_buffers`, CubeCL's `sync_buffers` on their handles)
   that returns any error the work writing them left. A device out-of-memory (§5, "Device out of
   memory") ends the load with `OutOfMemory` naming the param (its `WeightUpload` error carries the
   device), and every tensor uploaded so far, the failed one included, is freed, as for a cancelled
   load. Any other device error there is `Backend` naming the param. On the CPU nothing is deferred:
   the check returns at once, and a failed host allocation is reported by the upload itself.
   **Cost:** one sync per param (291 for the 8B), which also stops the host from preparing the next
   param while the device still copies the last one. Measured on lavapipe (release build, the 9
   tiny-model GGUF files of `llama_mha`, `llama_gqa` and `mistral_swa`, about 30 params each, median
   of 10 loads): 4 to 20 ms more per load (F16 files 9 to 21 ms → 18 to 33 ms, quantized ones 5 to
   6 ms → 8 to 11 ms; without the check the load returns before the device has finished, so part of
   the difference is work the first call waited for before); on the CPU no difference (within
   0.5 ms of noise). The 8B's `Engine::load` on the CPU (cloud, release, median of 3, two rounds):
   351 and 392 ms with the check, 350 and 372 ms without, within the rounds' spread (the check
   returns at once there). The GPU cost of the 8B is measured on the reference machine (#239).
   **The sync also bounds the device memory that queued uploads hold** (#239, owner decision of
   2026-12-29). Without it, the uploads of many params are queued before the device has run them,
   and their memory beyond the pools stays held until the next sync. On the Windows reference
   machine (the Vulkan RTX 3060 alone in its process, NVIDIA's Vulkan driver only, the same driver,
   two runs one right after the other), the 8B exit test without the sync (`main` `56458fd`) fails
   at the first logits read with `out of device memory allocating 430940160 bytes` for
   `output.weight`, with 4.17 GiB in CubeCL's pools and an `nvidia-smi` peak of 5,330 MiB on a
   675 MiB baseline; with the sync (PR 244 at `e6171ab`) it passes 3 of 3, with 4.58 GiB in the
   pools and a peak of 5,526 MiB on a 620 MiB baseline. In PR 244's diagnostic run the pools
   reserved what they used (padding near 0), so their page sizes were not the cause. Which memory
   the queued uploads hold (most likely wgpu's staging memory of uploads not yet submitted or
   polled) is inferred from these runs, not measured directly ([upstream-findings.md](../upstream-findings.md)
   M3-13).
   **Testing it** (owner decision P4): with `polypous-backend`'s `test-fault-injection` feature
   (never in a release build), `POLYPOUS_TEST_DEVICE_MEMORY_LIMIT_MIB` (whole MiB), or
   `polypous_backend::tensor::memory_limit::set_device_memory_limit` (bytes), sets a test-only
   device memory limit: a budget per device over every allocation through the backend's upload and
   fill entry points (`DynTensor::from_data`, `upload_words`, `zeros`/`ones`/`full`), counted from
   when the limit was set, frees not subtracted. An allocation past it fails as CubeCL's
   out-of-memory does: on a CubeCL device the allocation succeeds and the device keeps an
   `IoError::OutOfMemory` that the next buffer check returns as CubeCL's `ServerError` and the next
   read as the text Burn makes of it (each reported once); on the CPU the upload fails at once with
   CubeCL's message. `crates/polypous/tests/device_oom.rs` uses it on the CPU and on lavapipe;
   `crates/polypous-backend/tests/device_errors.rs` checks that a real CubeCL allocation error (an
   upload past the largest buffer: `IoError::BufferTooBig`, deferred) takes the same path, through
   a buffer check and through a read. The driver's own out-of-memory can't be forced on lavapipe (it
   allocates host memory; the process is killed or crashes first); the 8B on the RTX 3060 shows it
   (#239).

Weights are loaded once per model and shared, read-only, by every call that doesn't give its own
params (§3.2), and by every session (§7).

## 3. Calls

A call without a session (a **stateless call**, the M1 contract) takes the graph inputs and the
state values (graph-ir.md §2.5) by name, its mode (§3.1,
default `inference`), optionally the params (§3.2), and an optional cancellation token. It returns
the graph outputs by output name, in declaration order, every root-level state entry (expanded
names, `Analysis::state` order) in a separate list, and, in training mode, the updated running
statistics in a third list (§3.3). A call on a session (§7) gives the graph inputs only and returns
the outputs only; the state stays in the session.

Before the first node runs, in this order:

1. **Binding** (graph-ir.md §2.3.4 steps 1–5) through `Analysis::bind` on the given dtypes and
   shapes: a missing, extra or duplicate input or state value, a wrong dtype (`float` resolved to
   the compute dtype) or rank, a literal dim that differs, an inconsistent or out-of-range symbol,
   an inferred dim below 1 and overflow are `InvalidInput` naming the input, state entry, symbol or
   node.
2. **Devices:** every input and state value must live on the plan's device; otherwise
   `InvalidInput` naming the value and both devices. The runtime never moves a value between
   devices silently.
3. **Params:** if the call gives the params, the checks of §3.2.
4. **Mode:** in training mode, the checks of §3.1, in the order listed there; in inference mode,
   the tracked-tensor check of §3.2.
5. **Attention bounds (M3):** for every `transformer.attention` node with a KV cache whose `past`
   is a graph input (graph-ir.md §3.4.2), the runtime reads that input to the host (once per call,
   however many nodes share it) and checks `0 ≤ past` and `past + seq ≤ max_ctx` with the bound
   `seq` and `max_ctx` of the node, and, on a session, `past ≤ filled` of the node's cache entries
   (§7.3). The first failure, in plan order (iterations in order), is `InvalidInput` naming the
   node path, `past`, `seq` and `max_ctx` (or `filled`). A `past` computed by a node is checked the
   same way when its attention node runs, before the node writes anything.

`transformer.rope` positions are checked when the node runs, before it computes (graph-ir.md
§3.4.1), like the indices of `core.gather`.

Then every node runs in plan order. Op nodes call their `DynTensor` function with the
attributes of the analysis (defaults filled in) and the dim attributes evaluated by the binding;
params are the loaded model tensors, or the tensors the call gives (§3.2). In training mode
`nn.batch_norm` and `nn.dropout` run their training-mode computation (graph-ir.md §3.3). A `repeat` node runs its body `count` times: iteration 0
reads the carry values, iteration `i + 1` the `carry_out` values of iteration `i`; the repeat's
ports are the last iteration's `carry_out` values.

**State.** A node that reads a state entry sees the value given to the call, in every iteration
and after any update (graph-ir.md §2.5). The returned state of an entry is the value of its
update, or the given value unchanged if it has none. A KV cache entry (graph-ir.md §2.5, §3.4.2)
is written in place by its attention node: a cache value the caller gives to a stateless call is
consumed, and the call returns the written cache in the state list. If the caller kept a clone of
the given tensor, that clone is never changed (the backend copies before writing a shared
buffer). A body's `state_updates` of iteration `i`
update the expanded entry `state_prefix(i) + n`.

**Outputs** are returned only if the whole call succeeds; a failed or cancelled call returns no
partial results (no outputs, state or running statistics). A graph output may be a graph input or
state value; it is returned as given.

### 3.1 Mode

A call runs in `inference` mode (the default, the behavior of M1) or in
`training { seed: u64, step: u64 }` mode (graph-ir.md §3.1.10). The mode changes only what
`nn.batch_norm` and `nn.dropout` compute.

- `seed` and `step` key the dropout masks (graph-ir.md §3.1.12); the runtime uses them for nothing
  else. Every `u64` is valid. Two calls with the same graph, inputs, params, `seed` and `step` draw
  the same masks, on every device. Giving each forward pass its own `step` is the caller's job; the
  trainer's rule is in [training.md](training.md).
- The interpreter keeps no step counter, no masks and no running statistics between calls; the
  only state it keeps is a session's (§7), and sessions are inference only.

A training-mode call checks, after binding (§3 steps 1–3) and before any node runs, in this order:

0. **Inference-only ops (M3):** the graph (after expanding repeats) must contain no inference-only
   op (graph-ir.md §3.1.11: the `transformer` ops). Otherwise `UnsupportedOperation` naming the
   first such node path in plan order and the op.
1. **Compute dtype:** the plan's compute dtype must be `f32` in M2 (owner decision 6 for M2;
   graph-ir.md §3.1.11). Otherwise `UnsupportedOperation` naming the mode and the compute dtype.
2. **One use per running statistic:** after expanding repeats, every param that some
   `nn.batch_norm` node uses as `running_mean` or `running_var` must have exactly one use in the
   whole graph: one node, one role, one iteration. A param shared between `batch_norm` nodes, used in
   both roles, used by another op or role, or used by every iteration of a `repeat` (a
   `params_prefix` without `{i}`) is `UnsupportedOperation` naming the param and two of its uses
   (node paths, §5). PyTorch would update a shared running statistic once per use, in order; M2
   doesn't support that.
3. **Values per channel:** every `nn.batch_norm` node, in plan order (iterations in order), must
   have at least 2 values per channel, computed from the bound shape of its `x` (graph-ir.md §3.3).
   Otherwise `InvalidInput` naming the node path.

An inference-mode call makes none of these checks: a graph whose running statistics are shared
runs in inference mode as in M1.

### 3.2 Params given by the caller

By default a call reads the params loaded with the model (§2). A call may instead give the params
itself, as a map from param name to tensor. This is how the trainer runs the interpreter on its
param store ([ADR-0014](../adr/0014-training-on-dyntensor-with-own-optimizers.md)). Either mode may
use either source: the trainer's validation passes run in inference mode on its params.

Given params are checked before any node runs (§3 step 3), with the same strictness as a weight
file (§2):
- the map holds exactly the graph's declared params, unused ones included: a missing or extra name
  is `InvalidInput` naming it;
- each tensor has the compute dtype and exactly the declared shape, and lives on the plan's device;
  otherwise `InvalidInput` naming the param, the expected and the given dtype, shape or device. The
  one exception (M3) is a param used as `freq_factors` of `transformer.rope`: it must be `f32`
  whatever the compute dtype (with compute dtype `f32` the rule is the same), because the op reads
  it as `f32` values and an `f16` or `bf16` copy would already have rounded them (graph-ir.md
  §3.4.1); any other dtype is `InvalidInput` naming the param, `f32` and the given dtype.

Nothing is cast, copied or moved, and the tensor values aren't inspected. The checks use only
metadata, so they allocate nothing. The one exception (M3) is a given `freq_factors` param of
`transformer.rope`: its `f32` values are read to the host once, unchanged, and checked as in §2
step 7 (`InvalidInput` naming the param) before the first node runs.

**Tracked tensors and inference-only ops (M3).** If any given param, input or state tensor carries
autodiff tracking and the graph contains an inference-only op (graph-ir.md §3.1.11), the call
fails before any node runs with `UnsupportedOperation` naming the first such node path, in either
mode. This is a metadata check.

The runtime reads the given tensors and never changes them. If a param, input or state tensor
carries autodiff tracking (ADR-0014; for example a param the trainer marked as a leaf), the ops
record through it, so the outputs carry it too and the caller can back-propagate a loss computed
from them. The runtime itself never marks, detaches or back-propagates, except for the running
statistics (§3.3), and dropout masks are constants without tracking.

### 3.3 Running statistics

A training-mode call returns the new running statistics of every `nn.batch_norm` node it ran
(graph-ir.md §3.3): a list of (param name, tensor) pairs, in the order the nodes ran (iterations in
order), with each node's `running_mean` before its `running_var`. §3.1 check 2 makes every name
appear once. Each tensor has the compute dtype and the declared shape, lives on the plan's device
and carries no autodiff tracking.

The params themselves don't change: the caller writes the values back (the trainer, at the point
[training.md](training.md) specifies). An inference-mode call returns an empty list.

## 4. Cancellation

`CancellationToken` is a cheap-to-clone flag shared between clones. The runtime checks it before
every node (op or `repeat`) and before every iteration of a `repeat`. If it is set, the call stops
with `Cancelled`, naming the node or iteration it stopped before. Nodes that already ran are not
undone; nothing is returned.

## 5. Errors

`RuntimeError` has one variant per failure below. `RuntimeError::kind()` maps it to the
`polypous::ErrorKind` of [public-api.md](public-api.md) §2 rule 7; graph-ir.md §4.4 lists the
kinds of binding and device failures.

| Failure | Kind |
|---|---|
| Graph validation (§1 step 1) | `InvalidGraph` |
| Device lacks the compute dtype or a value dtype (§1 step 2), or an op reports an unsupported dtype or operation while running | `UnsupportedOperation` |
| The device is not available (backend not compiled in, no such device) | `BackendUnavailable` |
| Missing, extra, non-float or wrong-shape weight, a quantized row length that isn't a multiple of the block size, or a weight-map entry that doesn't fit its file (§2) | `InvalidInput` |
| Storage other than `F32`/`F16`/`BF16`, a native quantized format or a fallback type (§2 step 2) | `UnsupportedModel` |
| A weight (or a row chunk of a quantized one, or its `f32` staging tensor) not strictly below the device's largest buffer (§2 step 4); a state entry of a session likewise (§7.1); a host buffer for a weight that can't be reserved (§2 step 4) | `OutOfMemory` |
| A device out-of-memory (below): at a param's buffer check (§2 step 9, naming the param), a session's state allocation (§7.1), or while a call runs or reads its results (naming the node, or the read) | `OutOfMemory` |
| Weight file can't be read (I/O) | `Io` |
| Weight file malformed or truncated (header, offsets, index) | `InvalidInput` |
| Binding or device check of a call (§3) | `InvalidInput` |
| Given params with a missing or extra name, or a wrong dtype, shape or device (§3.2) | `InvalidInput` |
| Training mode with a compute dtype other than `f32`, or a running statistic with more than one use (§3.1) | `UnsupportedOperation` |
| Training-mode `nn.batch_norm` with one value per channel (§3.1) | `InvalidInput` |
| An inference-only op in a training-mode call, or in a call with tracked tensors (§3.1, §3.2) | `UnsupportedOperation` |
| `transformer.rope` `freq_factors` value not finite or not `> 0` (§2 step 7, §3.2) | `InvalidInput` |
| `transformer.rope` position outside `[0, 2^31 − 1]`; `transformer.attention` `past` negative, `past + seq > max_ctx`, or `past > filled` on a session (§3 step 5, §7.3) | `InvalidInput` |
| Session: state symbols missing, extra, out of range or rebound to another value; state given to a session call; training mode on a session; a call on a session that needs a reset; `truncate` with non-cache state (§7) | `InvalidInput` (`truncate`: `UnsupportedOperation`) |
| Allocating a session's state fails (§7.1) | `OutOfMemory` |
| Out-of-range index in `core.gather`, `core.index_select` or `nn.embedding` (graph-ir.md §3.1.8) | `InvalidInput` |
| Cancelled (§4) | `Cancelled` |
| Backend failure while running or uploading, other than a device out-of-memory | `Backend` |
| A broken invariant (cycle, missing param or attribute after validation, a backend shape error after binding) | `Internal` |

- **Every error raised while running a node carries the node path**: the ids of the enclosing
  `repeat`s with their iteration, then the node id, joined by `/`: `fc1`, `layers[3]/attn`,
  `outer[1]/inner[0]/mlp`.
- Backend errors are kept as `TensorError` values (`source()`), not only as text, so the facade
  can inspect them.
- **Device out of memory** (owner decision P3 of #239/#240). The backend classifies every device
  error it gets from CubeCL: `TensorError::OutOfMemory` (naming the device) or
  `TensorError::Backend`. **By CubeCL's error variant** where the backend sees one (a buffer check,
  §2 step 9): out of memory if the `ServerError` is, or has as a root through `Several`,
  `Unwritten` and `IoError::StorageMappingFailed`, an `IoError::OutOfMemory` (the driver had no
  memory: Vulkan's `VK_ERROR_OUT_OF_DEVICE_MEMORY`/`VK_ERROR_OUT_OF_HOST_MEMORY`, CUDA's
  `CUDA_ERROR_OUT_OF_MEMORY`), an `IoError::BufferTooBig` (an allocation larger than any page the
  device holds; §2 step 4 keeps it from happening) or a `LaunchError::OutOfMemory`. **Otherwise by
  its message**: a read goes through Burn, which passes CubeCL's error on as text; it is out of
  memory if the text contains one of those variants' messages as CubeCL 0.11.3 writes them
  (`out of device memory allocating`, `can't allocate buffer of size`, `An out-of-memory error
  happened during launch`; a unit test pins them to the variants, re-checked on a CubeCL
  upgrade). Every other device error stays `Backend`. The runtime maps
  `TensorError::OutOfMemory` to `OutOfMemory` wherever a `TensorError` reaches it (an upload, a
  node, a quantized op, a read); the facade puts the device in `context.device`. Because CubeCL
  defers the error, an out-of-memory of one node's output can surface at a later node or at the
  read of the results; it is still `OutOfMemory`.
- **A device that stops responding** (#241). A blocking wait on the device (a read, a buffer check)
  that runs past its deadline is `TensorError::DeviceNotResponding`, and one that panics, or a read
  whose device copy fails as on a lost device, is `TensorError::DeviceFailed`, both naming the
  device ([placement.md §1, "Devices that stop responding"](placement.md#1-device-discovery)). The
  runtime maps both to `Backend` wherever it reaches them, also in a session's state allocation (§7.1 step 3:
  it is not an out-of-memory); the facade puts the device in `context.device`. Later uses of the
  device are `DeviceUnavailable` (`BackendUnavailable`).
- Weight errors name the tensor; binding errors name the input, state entry, symbol or node.
- The runtime never panics on a graph, a weight file, call inputs or given params.

## 6. Tracing

A call can record, after each executed step (each op node, each `repeat` as a whole, and body
nodes per iteration), the node path and the names of the values alive at that moment. This is for
tests and debugging (it shows §1 step 4 at work); it doesn't change results.

## 7. Sessions

A **session** keeps a graph's state between calls (graph-ir.md §2.5), for example the KV caches of
a text-generation conversation ([pipelines.md](pipelines.md)). It belongs to one model (plan and
weights) and lives on the plan's device. Many sessions can share one model; each has its own state.
Calls on one session are sequential (the runtime takes the session exclusively for a call); calls
on different sessions of a model may run concurrently. Stateless calls (§3) stay available for every
graph, with or without state.

### 7.1 Creating a session

`Session::new(model, state_dims)` takes a value for **every symbol that appears in a state shape**
(after expanding repeats; `batch` and `max_ctx` in graph-ir.md §2.5's example), and for no other
symbol. There is no separate `max_context` setting: the context length is the value of the cache
shapes' symbol, which the pipeline chooses (pipelines.md's `max_context`).

1. A missing or extra symbol, or a value outside the symbol's `min`/`max`, is `InvalidInput`
   naming the symbol.
2. Every state shape is evaluated with checked arithmetic (dims ≥ 1, element counts in `u64` and
   `usize`, else `InvalidInput` naming the entry), and its byte size in the entry's dtype (`float`
   resolved to the compute dtype) must be strictly below the device's largest buffer (§2 step 4),
   else `OutOfMemory` naming the entry, its size and the limit. These checks run for every entry
   before anything is allocated.
3. Every entry is allocated once, filled with zeros of its dtype (its `init`, graph-ir.md §2.5), on
   the plan's device, and its buffer is checked as a param's is (§2 step 9: one device sync per
   entry, so a deferred out-of-memory is reported here and not by the first call). If an
   allocation fails, the entries allocated so far are released and the result is `OutOfMemory`
   naming the entry; a device error that is not out of memory (§5) is `Backend` naming the entry.
   `reset` (§7.5) checks an entry it has to allocate again the same way. State is never reallocated afterwards: a decode step
   allocates no state ([placement.md §2](placement.md#2-placement-blocks)'s `state_bytes` counts it at creation).
4. Every KV cache entry gets `filled = 0` (§7.3).

### 7.2 Calls on a session

A call on a session gives the graph inputs (and optionally params, §3.2), never state values
(`InvalidInput` naming the entry). The checks of §3 run with the session's state in place of given
state values; a symbol bound at creation must bind to the same value in the call (`InvalidInput`
naming the symbol, the session's value and the call's). Session calls run in inference mode in M3:
a training-mode call on a session is `InvalidInput` (training graphs have no state, training.md
§2.10). The call returns the graph outputs only.

**Updates.** When the call succeeds, every state entry with an update holds its updated value for
the next call (graph-ir.md §2.5); the others are unchanged. A KV cache entry is updated **in
place** by its attention node (graph-ir.md §3.4.2): the runtime moves the cache tensor into the node
so that the backend sees the only reference, and the write touches positions `[past, past + seq)`
only, with no copy of the cache per call, and a call allocates nothing that outlives it. A test
checks this on every device: the cache buffers stay the same across decode steps and `reset`, and
the device's memory use is constant over decode steps that repeat one shape and across `reset`.
Over decode steps with a growing key length the memory is reported, not checked: every such step
is a new kernel shape, and the backend may keep launch metadata per kernel shape, bounded by the
number of distinct shapes (CubeCL does, [upstream-findings.md](../upstream-findings.md) M3-10; owner
decision of 2026-12-15). Every other
update produces a new tensor; the session swaps it in when the call succeeds and keeps the old
value until then.

### 7.3 Filled length

For each KV cache entry the session keeps **`filled`**: how many leading positions hold keys or
values written by successful calls. It starts at `0`.
- Before its attention node writes, `past ≤ filled` must hold for both of the node's entries (§3
  step 5); otherwise `InvalidInput` naming the node, `past` and `filled`. So a call can never attend
  to a position that no call has written, or that was truncated away.
- After a successful call, each entry's `filled` is `past + seq` of its node, also when that is
  less than before (rewriting from `past` makes later positions stale).
- The session reports `filled` per entry and their minimum (in a model with one `past` they are all
  equal).

### 7.4 Failed and cancelled calls

A call that fails or is cancelled (§4: between nodes, never inside one) returns nothing (§3) and
leaves the session usable, without any copy kept for it:
- every state entry that is not a KV cache entry keeps its value from before the call;
- every KV cache entry keeps positions `[0, past)` unchanged (its node writes only from `past` on),
  and its `filled` becomes `past` if its node ran, else stays as it was.

So the caller can retry the same call (same `past`, same tokens), or continue from any shorter
prefix, and gets exactly the results of an uninterrupted run.

**Exception: device errors.** After a `Backend`, `OutOfMemory` or `Internal` error in a session
call, the device buffers can't be trusted. The session is marked as **needing a reset**: every later
call fails with `InvalidInput` ("the session needs a reset", naming the original error kind) until
`reset`. The pipeline acts on the original error kind: reset, then recompute from the prompt.

### 7.5 Reset and truncation

- **`reset()`** fills every state entry with zeros again (no reallocation), sets every `filled` to
  `0`, and clears the needs-a-reset mark.
- **`truncate(n)`** sets `filled = min(filled, n)` for every KV cache entry. It moves no data:
  positions from `n` on are never read before a later call writes them (graph-ir.md §3.4.2). A graph
  with state entries that are not KV caches can't be truncated (`UnsupportedOperation` naming the
  entry), because their value has no prefix.
- **Prefix reuse** (pipelines.md: the session reuses the longest common token prefix):
  `truncate(n)` to the common prefix, then a call with `past = n` and the remaining tokens.

