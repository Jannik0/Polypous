# Spec: Public API and Embedding Rules

**Status:** Draft. The facade grows from M1, the C ABI comes in M7. Binding: §1.1–§1.5, §2 and §4 (implemented: §1.1–§1.3 in M0–M1, §1.4 in M2, §1.5 in M3 with #150). **Crates:** `polypous`, `polypous-capi`
**Decision:** [ADR-0008](../adr/0008-wrapper-friendly-api.md)

Primary users are app developers, often building Electron apps through a Node.js native addon they
write themselves. The Rust API must therefore be easy to wrap. Every public item follows the rules in §2.

## 1. Shape of the API (illustrative)

```rust
use polypous::{Engine, EngineConfig, ModelSource, LoadOptions, CancellationToken, ProbeOptions};

let engine = Engine::new(EngineConfig::default())?;          // device discovery: probe cache, else prober process
for d in engine.devices() { println!("{d:?}"); }

// Optional: probe again at any time, e.g. a "Re-scan hardware" button (ADR-0013).
let report = engine.refresh_devices(
    ProbeOptions { force: true, ..Default::default() },      // ignore the cache
    &CancellationToken::new(),
    |event| println!("{event:?}"),                           // ProbeStarted, DeviceProbed, ...
)?;

// Optional, M4 (placement): inspect before loading.
let plan = engine.plan(&ModelSource::path("llama-3-8b.Q4_K_M.gguf"), &LoadOptions::default())?;
println!("{}", plan.summary());                              // memory per tier, speed estimate, warnings

let model = engine.load(                                     // §1.5
    ModelSource::path("llama-3-8b.Q4_K_M.gguf"),
    LoadOptions::default(),
    &CancellationToken::new(),
    |event| println!("{}", event.to_json()),                 // stage_started, definition_selected, …, loaded
)?;

let chat = model.text_generation()?;                          // Err if the model's task differs
let session = chat.new_session(TextSessionOptions { max_context: Some(4096), ..Default::default() })?;

let result = session.generate(
    TextRequest::chat(vec![Message::user("Hello!")]),
    &CancellationToken::new(),
    |event| if let TextEvent::Token { text_delta, .. } = event { print!("{text_delta}") },
)?;
```

Builder/training side:

```rust
let graph = polypous::Graph::from_json(&json)?;               // or build programmatically
let report = graph.validate();                                 // all errors with node ids
let trainer = engine.trainer(&graph, TrainingConfig::from_json(&cfg)?, TrainerOptions::default(), &cancel)?;
let outcome = trainer.run(&cancel, |event| { /* started, step, epoch_finished, ... */ })?;
trainer.export("model.graph.json", "model.safetensors")?;     // §1.4
```

## 2. Wrapper-friendliness rules (binding for all public items)

1. **No generics or lifetimes in public types.** No `Engine<B: Backend>`, no `Model<'a>`. Backend
   choice is a runtime value.
2. **Handles.** Public objects (`Engine`, `Model`, `Session`, `Trainer`) are cheap-to-clone handles
   (`Arc` inside), `Send + Sync + 'static`. Dropping the last handle frees resources; there is no
   required `close()`, but one is provided for deterministic release.
3. **Plain data across the boundary.** Configs, requests, results and events are serde structs/enums
   whose JSON form is stable and documented (and exported as JSON Schema). Every function that takes
   a config struct must be equivalent to one taking its JSON.
4. **Tensors** cross the boundary as `TensorData { dtype, shape: Vec<u64>, bytes: Vec<u8> }`
   (little-endian, row-major). There are no Burn types, and no zero-copy promises, in the public API.
   Element encodings: IEEE 754 for `f32`/`f16`, bfloat16 for `bf16`, two's complement for
   `i64`/`i32`, and one byte per element for `bool` (`0` false, `1` true; any other byte is an
   error). `bytes.len()` must equal the product of `shape` times the element size; a dimension may
   be `0`. Malformed data is an `InvalidInput` error, never a panic.
5. **Blocking calls + callbacks + cancellation.** Long operations block the calling thread, report
   through a callback, and take a `CancellationToken`. No async runtime is required. Wrappers call
   them from a worker thread.
6. **Callbacks may come from any thread**, but never concurrently for the same call, and always in
   order. Callbacks must not call back into the same session (documented; detected and errored).
7. **Errors** are `polypous::Error { kind: ErrorKind, message: String, context: ErrorContext }`.
   `ErrorKind` is a stable, non-exhaustive enum:
   `InvalidInput, InvalidGraph, UnsupportedModel, UnsupportedOperation, Io, OutOfMemory,
   BackendUnavailable, Backend, Cancelled, Internal`. Messages are suitable to show to end users,
   while `context` carries technical details (node id, file, tensor name, device).
8. **No panics across the API.** The facade catches panics at the boundary and turns them into `Internal` errors.
   Catching needs unwinding: an application must build with `panic = "unwind"` (Rust's default). With
   `panic = "abort"`, any panic ends the process, including the ones Polypous catches on untrusted
   input in its dependencies (the `tokenizers` crate on some malformed `tokenizer.json` files,
   register M3-8).
9. **No global state.** Several `Engine`s may coexist. Logging goes through `tracing`, and the app
   installs its own subscriber, or calls `polypous::logging::init_default()`.
10. **Strings are UTF-8**; paths are accepted as `&Path` and as UTF-8 strings.

## 3. C ABI (M7)

`polypous-capi` mirrors the facade 1:1 using the rules above:

```c
uint32_t   pp_abi_version(void);
pp_status  pp_engine_new(const char* config_json, pp_engine** out);
void       pp_engine_free(pp_engine*);
pp_status  pp_engine_devices_json(pp_engine*, char** out_json);
pp_status  pp_model_load(pp_engine*, const char* source_json, const char* options_json,
                         pp_cancel* cancel, pp_event_cb cb, void* user, pp_model** out);
pp_status  pp_text_session_new(pp_model*, const char* options_json, pp_text_session** out);
pp_status  pp_text_generate(pp_text_session*, const char* request_json, pp_cancel*,
                            pp_event_cb cb, void* user, char** out_result_json);
const char* pp_last_error_json(void);       /* thread-local, valid until next call on this thread */
void       pp_string_free(char*);
typedef void (*pp_event_cb)(void* user, const char* event_json);
```

- Everything structured is JSON (UTF-8). Strings returned to the caller are freed with `pp_string_free`.
- Handles are opaque pointers. Every `*_new` has a `*_free`.
- `pp_cancel` is created and triggered by the caller from any thread.
- The header is generated with `cbindgen`. ABI changes bump `pp_abi_version`.

### 1.1 Device probing ([ADR-0013](../adr/0013-crash-safe-device-probing.md))

Implemented in M0 (issue #14). Behavior: [placement.md §1](placement.md#1-device-discovery), "The probe".

| Item | Purpose |
|---|---|
| `polypous::probe::probe_devices(options, cancel, on_event) -> Result<ProbeReport, Error>` | Run the probe without an `Engine` (cache, prober process, recovery, fallback) |
| `Engine::refresh_devices(options, cancel, on_event) -> Result<ProbeReport, Error>` | Probe again and update a running engine's device list (all devices, or only `options.devices`). Loaded models keep their placement. `prober_path` and `probe_cache_dir` default to the engine's; the other options are used as given |
| `Engine::probe_report() -> ProbeReport` | The report of the probe behind the current device list |
| `polypous::probe::run_prober_if_requested()` | First line of `main` in Rust apps that link Polypous: lets Polypous use the app itself as the prober. When started as `<app> --polypous-prober --request <json>` it runs the probe and exits; otherwise it returns normally |
| `polypous::probe::run_prober(request_json) -> i32` | Runs the prober in this process (stdout protocol) and returns the exit code; `polyp probe --json` uses it |
| `ProbeOptions` | `force` (ignore the cache), `devices` (subset), `isolation` (`auto` \| `out_of_process` \| `in_process`), `timeout_per_device_ms` (default 60000, 1 ms to one day), `software_rasterizers` (default false), `prober_path`, `probe_cache_dir`. JSON object, unknown fields rejected, `from_json`/`to_json` |
| `ProbeEvent` | JSON `{"event":"probe_started"}`, `{"event":"device_enumerated","id":…}`, `{"event":"device_probed","device":…,"cached":bool}` (`primary` is always false here), `{"event":"probe_finished","report":…}`; in that order, `probe_finished` last unless an error is returned |
| `ProbeReport` | `devices` (probe order, `primary` and `physical_gpu` set), `isolated` (every result in the report came from a prober process), `cache_hits` (ids), `prober_starts`, `fingerprint_known`, `warnings` (including why a compiled-in GPU backend has no device, placement.md §1). Plain JSON data |
| `CancellationToken` | `new`, `cancel`, `is_cancelled`; clones share one flag. Cancelling kills a running prober; the call returns `Cancelled` |
| `EngineConfig::probe_report` | Use a report the app produced itself; Polypous then starts no probe (`primary` is recomputed) |
| `EngineConfig::prober_path`, `EngineConfig::probe_cache_dir` | Where the prober executable and the probe cache are |
| `EngineConfig::probe_isolation`, `EngineConfig::probe_timeout_per_device_ms` | `isolation` and `timeout_per_device_ms` for `Engine::new` |

Errors: `InvalidInput` (timeout out of range), `Cancelled`, `BackendUnavailable` (`out_of_process`
without a working prober), `Internal` (caught panic). Device problems are statuses, never errors.

C ABI (M7): `pp_probe_devices`, `pp_engine_refresh_devices`, and the entry point the tiny
`polypous-probe` executable calls.

### 1.2 Engine, devices and errors (M0, issue #6)

Implemented so far: `Engine::new`, `Engine::devices`, `Engine::primary_gpu`, `Engine::config`,
`Engine::probe_report`, `Engine::refresh_devices`, `EngineConfig` (with `from_json`/`to_json`), the
device types below, the probe API of §1.1 and `Error`. The CLI's
`polyp devices --json` prints exactly `Engine::devices()` as JSON (`--json --report`:
`Engine::probe_report()`); without `--json` it prints a table with one row per device, whose `ID`
column is the device id that `--device` takes (`cuda:0`, `vulkan:discrete_gpu:0`, `cpu`; the id
syntax below); `polyp devices` options `--software-rasterizers`, `--isolation`,
`--probe-cache-dir`, `--prober-path`, `--timeout-per-device-ms` set the `EngineConfig` fields.

| Item | Behavior |
|---|---|
| `Engine::new(config) -> Result<Engine, Error>` | Discovers and probes every device of every compiled-in backend (placement.md §1: probe cache, else prober process, else in process with crash journal), then marks the primary GPU. A failing device is reported as unavailable, never as an error. A panic becomes `Internal`. Passes the probe's results to the backend, so the first Vulkan open of the process opens only Vulkan devices a probe found available and none found unavailable (see below) |
| `Engine` | `Arc` handle: `Clone + Send + Sync + 'static`, no generics or lifetimes. No `close()` yet: it holds no resources that need deterministic release until models can be loaded |
| `engine.devices() -> Vec<DeviceInfo>` | All devices in probe order (GPU priority order, the CPU last), the primary GPU with `primary: true` |
| `engine.primary_gpu() -> Option<DeviceInfo>` | The device with `primary: true`, or `None` (CPU only) |

**The first Vulkan open.** With the prober process or a probe-cache hit, `Engine::new` opens no
device in the app's process. The first use of a Vulkan device in the process (loading a model or
creating a trainer on it, its first tensor) opens every Vulkan device of the open set first, once per
process, so no temporary Vulkan instance can be created while Vulkan compute runs
([placement.md §1, "Remaining window"](placement.md#1-device-discovery)). That first call costs one
device open per Vulkan device of the set, once per process, without running a kernel (on the
reference machine about 0.2–0.3 s for the RTX 3060 and about 20–30 ms for the Iris Xe, in debug and
release builds alike); later calls cost nothing extra. A device that
fails that open is unavailable for the rest of the process (a `BackendUnavailable` error for a load
or trainer on it) and is not opened again. The set is process-wide hardware state like the
enumeration cache: every `Engine` contributes its probe results until the step has run, and a device
any engine's probe found unavailable is not in it. That is consistent with rule 9 in the same sense
as the enumeration cache: it holds facts about the hardware (which devices are open, which the GPU
runtime keeps for the whole process anyway), no configuration, and it changes no engine's devices or
results.

**`EngineConfig` JSON.** An object; every field is optional, so `{}` is the defaults. Unknown
fields, and any JSON that is not an object, are an `InvalidInput` error (so a misspelled option never
goes unnoticed). `to_json` writes every field.

| Field | Type, default | Meaning |
|---|---|---|
| `software_rasterizers` | bool, `false` | Open and probe software rasterizers (Vulkan/Metal adapters of type `cpu`: lavapipe, SwiftShader, …). Off: they are listed with the reason `software_rasterizer_skipped` and never opened ([placement.md §1](placement.md#1-device-discovery)). They are never the primary GPU either way. `polyp devices` uses the default |

| `probe_report` | `ProbeReport` or null, null | A report the app produced itself; no probe runs |
| `prober_path` | path string or null, null | The prober executable (else the current executable if it called `run_prober_if_requested`, else in-process probing) |
| `probe_cache_dir` | path string or null, null | Probe cache and crash journal directory (else the platform cache directory) |
| `probe_isolation` | `"auto"` \| `"out_of_process"` \| `"in_process"`, `"auto"` | Where `Engine::new` probes |
| `probe_timeout_per_device_ms` | integer, 60000 | Prober timeout per device |
| `device_timeout_ms` | integer 1–86,400,000, 300000 | The deadline of every blocking wait on a device (a read, a buffer check, a sync, the memory cleanup of a `close`) in the calls on this engine's models, sessions and trainers ([placement.md §1, "Devices that stop responding"](placement.md#1-device-discovery), #241). A wait past it fails with `Backend` naming the device (`context.device`), which may have been lost, and the device is refused for the rest of the process (`BackendUnavailable`). Out of range (0, or more than a day) is `InvalidInput` in `from_json` and `Engine::new`. The default is far above any normal wait: the longest is logged at `debug` (`longest device wait so far`). The constants are `DEFAULT_DEVICE_TIMEOUT_MS` and `MAX_DEVICE_TIMEOUT_MS` |

Later fields (placement options with M4) are optional with documented defaults, so `{}` stays
valid.

**Device JSON** (`DeviceInfo`, an array of them from `devices()`). The fields, names and values are
those of the backend's `DeviceInfo` in [placement.md §1](placement.md#1-device-discovery), plus
`physical_gpu` and `primary`. The facade has its own types (`polypous::DeviceInfo`, `DeviceId`, `BackendKind`,
`AdapterKind`, `DeviceKind`, `PhysicalIdentity`, `DeviceCapabilities`, `DeviceStatus`,
`UnavailableReason`) and converts from `polypous_backend::device`, so the backend can change
without changing this JSON.

```jsonc
{
  "id": {"backend": "cuda", "index": 0},       // or {"backend":"vulkan"|"metal","adapter":"discrete_gpu"|"integrated_gpu"|"virtual_gpu"|"cpu"|"other","index":0}, {"backend":"cpu"}
  "backend": "cuda",                           // "cuda" | "metal" | "vulkan" | "cpu"
  "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "vendor": "NVIDIA",                          // string or null
  "driver": null,                              // string or null
  "kind": "discrete",                          // "discrete" | "integrated" | "cpu" | "other"
  "dedicated_memory": 6441926656,              // bytes or null (null for the CPU)
  "free_memory": 5939134464,                   // bytes or null
  "unified_memory": false,
  "identity": {"pci_bus_id": "0000:01:00.0", "luid": null, "registry_id": null},
  "capabilities": {"f16": true, "bf16": true, "subgroup_size_min": 32, "subgroup_size_max": 32,
                   "max_buffer_size": 6441926656, "max_shared_memory": 49152, "compute_units": 30},
  "status": {"state": "available", "isolated": false},
      // or {"state":"not_probed"}, {"state":"unavailable","reason":{"code":"probe_failed","message":"…"},"isolated":false};
      // reason codes: crashed_during_probe, probe_timed_out, probe_failed (+message), library_missing (+library),
      // software_rasterizer_skipped (listed, not opened; EngineConfig.software_rasterizers opts in)
  "physical_gpu": 0,                           // index of the physical GPU, or null (CPU, software rasterizers)
  "primary": true                              // the primary GPU (placement.md §1); at most one device, none for CPU only
}
```

`physical_gpu` numbers the physical GPUs of the list, 0, 1, …, in the order they first appear.
Devices with the same number are one card reached through different backends (the RTX 3060 through
CUDA and Vulkan), matched by `identity` with the rule of placement.md §1. It is `null` for devices
of kind `cpu` (the CPU and software rasterizers). `polyp devices` shows it in its `GPU` column.

Every field is always present (`null` when unknown). Readers must accept new fields and new enum
values (the Rust types are `#[non_exhaustive]`).

**Error JSON.** `{"kind":"invalid_input","message":"…","context":{"operation":"…","details":"…"}}`.
`kind` is the `snake_case` name of an `ErrorKind` from §2 rule 7 (`invalid_input`, `invalid_graph`,
`unsupported_model`, `unsupported_operation`, `io`, `out_of_memory`, `backend_unavailable`, `backend`,
`cancelled`, `internal`). `message` is for end users. `context` fields are strings, optional and
omitted when absent:

| Field | Meaning |
|---|---|
| `operation` | The facade call that failed, for example `engine_new`, `engine_load_graph`, `model_run` |
| `details` | The underlying error or panic message (for an invalid graph: every diagnostic, one per line) |
| `node` | The node: a graph node id from a validation diagnostic, or the runtime's node path (`fc1`, `layers[3]/attn`, runtime.md §5) |
| `pointer` | JSON pointer (RFC 6901) into the graph document, from a validation diagnostic, or into a training config or checkpoint `state.json` (§1.4) (`""` is the whole document) |
| `tensor` | A weight (param), input, output or state entry name, or a tensor of a tensor file |
| `file` | The file concerned (graph, weight file or shard, tensor file), as given |
| `device` | The device, in its id syntax (`cpu`, `cuda:0`, `vulkan:discrete_gpu:0`, §1.3) |

Readers must accept new context fields.

**Logging.** Discovery logs through `tracing` under the `polypous` target: per-device enumeration,
description and probe results at `debug` (`RUST_LOG=polypous=debug`), unavailable devices at
`warn`, the primary GPU at `info`.

### 1.3 Graphs and models (M1, issue #45)

Load a graph document ([graph-ir.md](graph-ir.md)), validate it, load it with safetensors weights
on one device, run it and save it. The facade is a thin layer over `polypous-ir` (validation) and
`polypous-runtime` ([runtime.md](runtime.md): plan, weights, calls, cancellation, errors); it adds
no op, shape or weight logic of its own beyond the `TensorData` checks of §2 rule 4. Training and
parameter initialization (M2), `.polyp` and GGUF (M3) and placement options (M4) come later.

```rust
use polypous::{CancellationToken, Engine, EngineConfig, Graph, GraphLoadOptions, NamedTensor, tensor_file};

let engine = Engine::new(EngineConfig::default())?;
let graph = Graph::from_file("mlp.graph.json")?;              // InvalidGraph with node and pointer
let mut options = GraphLoadOptions::default();                 // primary GPU, else the CPU; f32
options.weights = Some("mlp.safetensors".into());
let model = engine.load_graph(&graph, options, &CancellationToken::new())?;
println!("{}", serde_json::to_string(&model.info())?);         // device, inputs, outputs, state

let inputs = tensor_file::read("image.safetensors")?;         // Vec<NamedTensor>
let out = model.run(inputs, vec![], &CancellationToken::new())?;
tensor_file::write("logits.safetensors", &out.outputs)?;
model.save("model.graph.json", "model.safetensors")?;
```

**Items.**

| Item | Behavior |
|---|---|
| `Graph` | A loaded, valid graph. `Arc` handle: `Clone + Send + Sync + 'static`, immutable |
| `Graph::from_json(json: &str) -> Result<Graph, Error>` | Loads and validates a document (graph-ir.md §4, compute dtype `f32`). Any diagnostic is `InvalidGraph` (below) |
| `Graph::from_file(path) -> Result<Graph, Error>` | The same for a file: `Io` if it can't be read; a file larger than the document limit (graph-ir.md §4.3, 64 MiB) is `InvalidGraph` (`document_too_large`) without reading the rest; bytes that are not UTF-8 are `invalid_json` |
| `graph.to_json() -> String` | The canonical JSON form (graph-ir.md §6). `Graph::from_json(&g.to_json())` equals `g` |
| `graph.validate(&GraphValidateOptions) -> ValidationReport` | Validates again, for example with another compute dtype |
| `Graph::validate_json(json, &GraphValidateOptions) -> ValidationReport` | Every diagnostic of a document that may not load (editors, `polyp graph validate`) |
| `Graph::validate_file(path, &GraphValidateOptions) -> Result<ValidationReport, Error>` | The same for a file; `Io` if it can't be read |
| `Engine::load_graph(&graph, GraphLoadOptions, &CancellationToken) -> Result<Model, Error>` | Compiles the graph for one device and loads its weights (runtime.md §1, §2). Blocking |
| `Model` | A loaded model. `Arc` handle: `Clone + Send + Sync + 'static`; calls on clones share the weights, and may run concurrently from several threads |
| `model.info() -> ModelInfo` | Device, compute dtype, inputs, outputs, state entries and params |
| `model.graph() -> Graph` | The graph it was loaded from |
| `model.run(inputs, state, &CancellationToken) -> Result<RunOutput, Error>` | One call (runtime.md §3). Blocking |
| `model.save(graph_path, weights_path) -> Result<(), Error>` | Writes `model.graph.json` and `model.safetensors` (below) |
| `model.close()` | Frees the weights now (§2 rule 2) and returns what the model held on its device to the driver (below). Later `run` and `save` calls on any clone are `InvalidInput`; `info` and `graph` still work. Calls that are running finish first. Idempotent |
| `tensor_file::read(path) -> Result<Vec<NamedTensor>, Error>`, `tensor_file::write(path, &[NamedTensor])` | Named tensors from and to a safetensors file (below), for apps and the CLI |
| `DeviceId::parse(text) -> Result<DeviceId, Error>` (also `FromStr`) | The device id syntax that `Display` writes: `cpu`, `cuda:0`, `vulkan:discrete_gpu:0`, `metal:integrated_gpu:0` (adapters as in §1.2). Anything else is `InvalidInput` |

Paths are `impl AsRef<Path>`, so `&Path`, `PathBuf` and UTF-8 strings all work (§2 rule 10).

**`GraphValidateOptions` JSON.** `{"compute_dtype":"f32"}`: an object, every field optional,
unknown fields rejected (as `EngineConfig`, §1.2), `from_json`/`to_json`. `compute_dtype` is
`"f32"` (default), `"f16"` or `"bf16"` (`ComputeDtype`, graph-ir.md §2.2).

**`ValidationReport` JSON.** Plain data, the diagnostics in the order the checks ran:

```jsonc
{
  "valid": false,                                 // true iff diagnostics is empty
  "diagnostics": [
    {
      "code": "unknown_reference",                // stable code of graph-ir.md §4.2
      "node": "fc1",                              // node id as written (not qualified by repeats), or null
      "pointer": "/nodes/0/inputs/x",             // JSON pointer into the document; "" is the whole document
      "message": "unknown value `imgae`"          // human-readable
    }
  ]
}
```

For `graph.validate`, pointers point into the canonical form (`to_json`), which may differ from the
file the graph was loaded from. The validation functions never fail on a document: if validation
itself panics (a bug), the report has one diagnostic with the code `internal_error`, so a graph
never looks valid by accident.

**Invalid graphs.** `from_json` and `from_file` fail with `InvalidGraph`. `message` is
`The graph is not valid: <first diagnostic's message>` (with `(and N more errors)` when there are
more); `context.node` and `context.pointer` are the first diagnostic's (node omitted when it has
none), `context.details` lists every diagnostic, one per line, `context.file` the file. Use
`validate_json`/`validate_file` to get them as data. `load_graph` validates again with the
requested compute dtype; a graph that is valid with `f32` but not with that dtype is the same
`InvalidGraph` error.

**`GraphLoadOptions` JSON.** An object, every field optional, unknown fields rejected,
`from_json`/`to_json`:

| Field | Type, default | Meaning |
|---|---|---|
| `weights` | path string or null, null | A safetensors file, or a sharded checkpoint's `*.safetensors.index.json` (formats.md §1.5). Null: the graph must declare no params |
| `device` | device id (§1.2 JSON) or null, null | The device. Null: the engine's primary GPU, or the CPU if there is none |
| `compute_dtype` | `"f32"` \| `"f16"` \| `"bf16"`, `"f32"` | The compute dtype (graph-ir.md §2.2) |

`load_graph`, in this order:

1. **Device.** The device must be in `engine.devices()` with status `available`. A device that is
   unknown to the engine, unavailable (a failed probe, a skipped software rasterizer) or of a
   backend that isn't compiled in is `BackendUnavailable` with `context.device`. The default device
   needs no GPU: with no primary GPU it is the CPU.
2. **Plan** (runtime.md §1): validation with the compute dtype (`InvalidGraph`), then the device's
   dtype check. A compute dtype or value dtype the device lacks (`bf16` on Vulkan) is
   `UnsupportedOperation` with `context.device` (and `context.node` for a node output).
3. **Weights** (runtime.md §2): strict name match, storage dtype, shape, one rounding to the
   compute dtype. Errors name the tensor in `context.tensor` and the file in `context.file`.
4. **Cancellation** is checked before each step and after the last one; a cancelled load returns
   `Cancelled` and frees what it loaded. Since M3 the runtime also checks it between params while
   uploading (runtime.md §2 step 8).

The engine and the model are independent: a model keeps its device when the engine re-probes
(§1.1), and stays usable after the last `Engine` clone is dropped.

**`ModelInfo` JSON.** Plain data:

```jsonc
{
  "device": {"backend": "cpu"},                   // DeviceId JSON (§1.2)
  "compute_dtype": "f32",
  "inputs":  [ {"name": "image", "dtype": "f32", "shape": ["batch", 784]} ],    // declaration order
  "outputs": [ {"name": "logits", "dtype": "f32", "shape": ["batch", 10]} ],    // declaration order
  "state":   [ ],                                 // root-level state entries, expanded names, binding order
  "params":  [ {"name": "fc1.weight", "dtype": "f32", "shape": [128, 784],
                "storage": "f32", "quantized": false} ],  // declaration order; storage and quantized: §1.5
  "definition": null, "task": null                // §1.5; null for load_graph
}
```

`dtype` is a value dtype (`f32`, `f16`, `bf16`, `i64`, `i32`, `bool`) with `float` resolved to the
compute dtype; params have the compute dtype. A `shape` entry is a number for a literal dim and a
string for a symbolic one: a symbol (`"batch"`) or a dim expression in its canonical form
(`"seq + 1"`, graph-ir.md §2.3), as validation inferred it.

**Tensors.** `TensorData { dtype, shape: Vec<u64>, bytes: Vec<u8> }` with the encodings of §2
rule 4, and `NamedTensor { name, tensor: TensorData }`. JSON:
`{"name":"x","tensor":{"dtype":"f32","shape":[2,3],"bytes":[0,0,128,63,…]}}` (`bytes` as an array
of numbers; wrappers should pass tensors natively, not as JSON). `TensorData::validate` checks a
value: the byte length must equal the product of `shape` times the element size, computed with
checked arithmetic (an overflow is an error, not a panic), and every `bool` byte must be `0` or `1`;
errors are `InvalidInput`.

**Running.** `model.run(inputs: Vec<NamedTensor>, state: Vec<NamedTensor>, cancel)`:

1. Every input and state value is checked with `TensorData::validate`, and a dimension of size `0`
   is rejected (M1 graphs have no zero-size dims, graph-ir.md §2.3): `InvalidInput` with
   `context.tensor`.
2. The facade uploads each value to the model's device (the runtime never moves values, runtime.md
   §3). A rank outside 1–6 is `InvalidInput`; a dtype the device can't hold (`bf16` on Vulkan) is
   `UnsupportedOperation`. Values are uploaded before the binding check, so this happens before a
   dtype mismatch with the graph is detected.
3. The runtime binds and runs the graph (runtime.md §3, §4). Binding errors are `InvalidInput` with
   the input or state entry in `context.tensor` (or the node in `context.node`); errors while running
   carry the node path in `context.node`; a set token is `Cancelled` with the node it stopped before.
4. `RunOutput { outputs, state }`: every graph output in declaration order and every root-level state
   entry (expanded names, the order of `ModelInfo::state`), read back as `TensorData`. A failed call
   returns nothing.

State is passed in explicitly on every call; the model keeps none between calls (sessions are M3).

**Saving.** `model.save(graph_path, weights_path)` writes the graph's canonical JSON to
`graph_path` and every declared param to `weights_path` as one safetensors file (formats.md §1.6,
by param name, no metadata). Params a node uses are read back from the device in the compute dtype
they are held in (`F32`, `F16` or `BF16` storage): an `f16` model saves `F16` tensors. Declared
params that no node uses are not on the device (runtime.md §2 step 1); they are copied byte for byte,
in their stored dtype, from the weight file the model was loaded from, which is opened again for
this: if it is gone or no longer holds the tensor with the declared shape and a float storage, save
fails (`Io` or `InvalidInput` naming the tensor and the file). The weights file is written to a
temporary file first and renamed (formats.md §1.6), so an existing file is never half overwritten;
the graph file is written after it. Loading the saved pair with the same options gives a model whose
outputs are identical.

**Tensor files.** `tensor_file::read` opens a safetensors file (formats.md §1: whole header
validated, sizes checked before allocating) and returns every tensor in name order. Tensors must be
stored as `F32`, `F16`, `BF16`, `I64`, `I32` or `BOOL` (bytes `0`/`1`); any other dtype is
`InvalidInput` naming the tensor. `tensor_file::write` validates every value first, then writes
them with the safetensors writer (temporary file and rename; a duplicate name is `InvalidInput`).
File errors are `Io` (I/O) or `InvalidInput` (malformed, truncated) with `context.file`.

**Error mapping.** Runtime errors map through `RuntimeError::kind()` (runtime.md §5) to the
`ErrorKind` of the same name. `message` is `Could not load the model: …`, `The model run failed: …`
or `Could not save the model: …` followed by the runtime's description, which names the node,
tensor, file or device; `context` carries them as fields (`node`, `tensor`, `file`, `device`) and
`details` the runtime's error text. A cancelled call's message is `The operation was cancelled.`,
and a broken invariant's (`Internal`) asks to report a bug, with the runtime's text in `details`.

| Failure | Kind | Context |
|---|---|---|
| Graph document does not parse or fails validation | `InvalidGraph` | `node`, `pointer`, `details`, `file` |
| Device unknown, unavailable or not compiled in | `BackendUnavailable` | `device` |
| Compute dtype or a value dtype unsupported by the device | `UnsupportedOperation` | `device`, `node` |
| Missing, extra, wrong-shape or non-float weight; malformed or truncated weight file | `InvalidInput` | `tensor`, `file` |
| Unsupported float storage (`F64`, `F8_*`) | `UnsupportedModel` | `tensor` |
| Weight, graph or tensor file can't be read or written | `Io` | `file` |
| Malformed `TensorData`, zero-size dim, wrong input or state names, dtypes or shapes | `InvalidInput` | `tensor` (or `node`) |
| Out-of-range index while running | `InvalidInput` | `node` |
| Cancelled | `Cancelled` | `node` (if a node was next) |
| A model used after `close()` | `InvalidInput` | |
| Backend failure | `Backend` | `node` |
| A blocking wait on the device ran past `device_timeout_ms`, or failed as on a lost device (the device may have been lost; placement.md §1) | `Backend` | `device` (`node` where one ran) |
| A call on a model whose device stopped responding earlier in the process | `BackendUnavailable` | `device` |

**What `close` returns** (#241, owner decision 1 of Part B). GPU runtimes keep a freed tensor's
device memory in their pools for reuse, so freeing the weights alone gives the driver nothing back
(upstream register M3-16). When a model's weights are freed (at `close`, or at the last drop of the
model and of every handle and running call that holds them), Polypous also asks the device's
runtime to release every pool page that nothing uses any more (CubeCL's `memory_cleanup`), so
**what the closed model held goes back to the driver**. Pages that hold another live model's
weights or a session's caches stay. The cleanup also empties the device runtime's shared cache of
per-shape launch metadata (register M3-10), which belongs to no model. Other models on the device
rebuild its entries on their next launches, so their results don't change, but the device's bytes
in use can drop by the size of that cache (about 80 B per launch shape; #261). The cleanup waits for the device with the engine's
`device_timeout_ms`; if it fails, `close` logs a warning and still succeeds. A load that fails
returns what it uploaded the same way. Nothing is released on the CPU, whose tensors live on the
heap. A session's `close` doesn't clean up: its caches go back to the pools for the model's next
session.

**`CancellationToken`.** There is one token type for the whole API: `polypous::CancellationToken`
(§1.1, `new`, `cancel`, `is_cancelled`, `Clone`, `Default`, `Debug`) works for probing, loading and
running. It holds the runtime's token, and clones share one flag.

**CLI.** `polyp graph validate <file> [--json] [--compute-dtype D]` prints every diagnostic (code,
node, pointer, message) or, with `--json`, the `ValidationReport` JSON. `polyp run <graph>
[--weights FILE] --input NAME=FILE … --output FILE [--device ID] [--compute-dtype D] [--json]`
loads the graph through `load_graph`, reads each input from a safetensors file holding exactly one
tensor (of any name), runs it once, and writes every output, by name, to `--output`. `--device`
takes the id syntax above (`polyp devices` prints it). Graphs with state are rejected in M1 (the
initial state's shapes depend on the bound symbols); use `Model::run`. Exit codes: `0` success (or
a valid graph), `1` an error (`polypous::Error`: message and context on stderr, the error JSON with
`--json`), `2` a usage error, `3` `graph validate` found the graph invalid.

C ABI (M7): `pp_graph_from_json`, `pp_graph_validate_json`, `pp_engine_load_graph`,
`pp_model_info_json`, `pp_model_run`, `pp_model_save`.

### 1.4 Training (M2)

Train a graph from a training config ([training.md](training.md)), with events, cancellation,
checkpoints, resume and export. The facade is a thin layer over `polypous-train`; behavior,
config, events and checkpoints are specified in training.md, and this section gives the Rust and
JSON surface.

```rust
use polypous::{CancellationToken, Engine, EngineConfig, Graph, ResumeOptions, TrainerOptions, TrainingConfig};

let engine = Engine::new(EngineConfig::default())?;
let graph = Graph::from_file("cnn.graph.json")?;
let config = TrainingConfig::from_file("train.json")?;           // InvalidInput with a JSON pointer
let mut options = TrainerOptions::default();
options.base_dir = Some(".".into());                             // relative paths in the config
options.weights = Some("pretrained.safetensors".into());        // optional; other params use their init
let cancel = CancellationToken::new();
let trainer = engine.trainer(&graph, config, options, &cancel)?; // validates, reads the data, initializes

let outcome = trainer.run(&cancel, |event| println!("{}", event.to_json()))?;  // started, step, …, finished
println!("{:?} after {} steps", outcome.stop_reason, outcome.step);
trainer.export("model.graph.json", "model.safetensors")?;       // loads with Engine::load_graph

// Later, or in another process: continue from the newest checkpoint of the run directory.
let trainer = engine.resume_trainer("runs/mnist", ResumeOptions::default(), &cancel)?;
let outcome = trainer.run(&cancel, |_| {})?;
```

**Items.**

| Item | Behavior |
|---|---|
| `TrainingConfig` | The training config (training.md §2). `from_json(&str)`, `from_file(path)` (at most 1 MiB, `Io` if it can't be read), `to_json()` (canonical: every field, defaults filled in). Errors are `InvalidInput` with `context.pointer` (`precision` `f16`/`bf16`: `UnsupportedOperation`). Plain data; its fields are public |
| `TrainerOptions` | What a training run needs besides the config: `weights`, `base_dir`, `datasets` (below). `Default`, `from_json`/`to_json` |
| `InMemoryDataset` | `{ name: String, fields: Vec<NamedTensor> }`: a `tensors` dataset (training.md §3.5.1) |
| `Engine::trainer(&Graph, TrainingConfig, TrainerOptions, &CancellationToken) -> Result<Trainer, Error>` | Checks the config against the graph and the data, reads the datasets, loads the initial weights, computes the initial values and uploads the params, in the order of training.md §2.10. Blocking. Nothing trains yet |
| `Engine::resume_trainer(path, ResumeOptions, &CancellationToken) -> Result<Trainer, Error>` | A trainer restored from a checkpoint directory, or from the newest checkpoint of a run directory (training.md §5.4). Blocking |
| `ResumeOptions` | `device` (device id string or null: overrides the config's `device`), `base_dir` (path or null: overrides the checkpoint's), `datasets` (as in `TrainerOptions`), `discard_newer` (bool, `false`). `Default`, `from_json`/`to_json` |
| `Trainer` | A training run. `Arc` handle: `Clone + Send + Sync + 'static`, no generics or lifetimes. Holds the param store, the optimizer state and the datasets |
| `trainer.info() -> TrainerInfo` | Plain data: the `started` event's fields (training.md §4.1) with `step` the steps completed so far, `finished` (bool), and `trainable` (the trainable params as `{"name", "shape"}`, in declaration order). `to_json()` |
| `trainer.run(&CancellationToken, on_event: impl FnMut(TrainingEvent)) -> Result<TrainingOutcome, Error>` | Trains from the trainer's current step to the end, or until cancelled (training.md §1.2, §4). Blocking. Returns `Ok` also when cancelled (`stop_reason: "cancelled"`); calling `run` again continues. `InvalidInput` if the trainer is running (another clone, or its own callback), has finished, or has failed |
| `trainer.export(graph_path, weights_path) -> Result<(), Error>` | Writes the current model, loadable by `Engine::load_graph` (training.md §5.5). `InvalidInput` while running or after a failed run |
| `trainer.close()` | Frees the device memory and the datasets now (§2 rule 2), and returns it to the driver as `Model::close` does (§1.3, "What `close` returns"; also at the last drop). A running `run` finishes first. Later `run` and `export` calls on any clone are `InvalidInput`; `info` still works. Idempotent |
| `TrainingEvent` | The events of training.md §4.1, a `#[non_exhaustive]` enum. `to_json()`; JSON `{"event": "started", …}` |
| `TrainingOutcome` | Plain data (below), the value `run` returns and the `finished` event carries. `to_json()` |

Paths are `impl AsRef<Path>` (§2 rule 10). `TrainingConfig`, `TrainerOptions`, `ResumeOptions`,
`TrainingEvent`, `TrainingOutcome` and `TrainerInfo` are serde types whose JSON is the documented
form; every function that takes one is equivalent to taking its JSON (§2 rule 3).

**`TrainerOptions` JSON.** An object, every field optional, unknown fields rejected:

| Field | Type, default | Meaning |
|---|---|---|
| `weights` | path string or null, null | Initial weights: a safetensors file or a sharded checkpoint's index (formats.md §1.5). It may hold a subset of the params; the others use their `init` (training.md §2.10 step 7). Null: every param uses its `init` |
| `base_dir` | path string or null, null | The directory relative paths in the config are resolved against. Null: the process's current directory |
| `datasets` | array, `[]` | `InMemoryDataset`s, `{"name": "…", "fields": [NamedTensor JSON, …]}` (§1.3), at most 64, names unique. Wrappers should pass tensors natively, not as JSON |

**`TrainingOutcome` JSON.**

```jsonc
{
  "stop_reason": "completed",            // or "cancelled"
  "step": 4220,                          // optimizer steps completed
  "epochs_completed": 5,
  "final_metrics": {"train.loss": 0.021, "train.accuracy": 0.993, "val.loss": 0.031, "val.accuracy": 0.990},
                                         // the last finished epoch's metrics; {} if none finished
  "best": {"metric": "val.accuracy", "value": 0.9912, "epoch": 3, "step": 3376,
           "checkpoint": "runs/mnist/step-000000003376"},   // null without checkpoint.keep_best
  "history": [ {"epoch": 0, "step": 844, "metrics": {…}}, … ],   // every finished epoch (training.md §5.2)
  "last_checkpoint": "runs/mnist/step-000000004220",          // or null
  "elapsed_seconds": 812.5               // wall-clock time of every run of this training (informative)
}
```

Numbers follow training.md §4.1 (non-finite values as `"nan"`, `"inf"`, `"-inf"`). Readers must
accept new fields.

**Errors** are those of training.md §6, with `message` `Could not create the trainer: …`,
`Could not resume training: …`, `Training failed: …` or `Could not export the model: …` followed by
the description, and `context.operation` `engine_trainer`, `engine_resume_trainer`, `trainer_run`
or `trainer_export`.

**Threading.** `run` blocks the calling thread and runs the steps on Polypous's threads; the
callback runs on the calling thread or a worker thread (§4). One `run` at a time per trainer.
Several trainers, and models, may run at the same time on one engine; they don't share state (§2
rule 9), only the device.

**CLI.** `polyp train`:

```text
polyp train <graph> --config <file> [--weights FILE] [--device ID] [--json]
            [--export-graph FILE --export-weights FILE]
polyp train --resume <dir> [--device ID] [--discard-newer] [--json]
            [--export-graph FILE --export-weights FILE]
```

- A new run loads `<graph>` (`Graph::from_file`) and `--config` (`TrainingConfig::from_file`), with
  `TrainerOptions::base_dir` the config file's directory and `weights` from `--weights`. `--device`
  replaces the config's `device`.
- `--resume` takes a checkpoint or run directory (`Engine::resume_trainer`; `--device` and
  `--discard-newer` set `ResumeOptions`). `<graph>`, `--config` and `--weights` with `--resume` are a
  usage error. A config with a `tensors` dataset can't be used from the CLI (`InvalidInput`).
- Output: one line per event on stdout (epoch, step, loss, learning rate, metrics, checkpoint
  paths). With `--json`, each event's JSON on its own line (JSON Lines), the `finished` event last.
- `--export-graph` and `--export-weights` (both or neither) call `Trainer::export` after the run,
  also after a cancelled one.
- The first Ctrl-C (SIGINT; Ctrl-C or Ctrl-Break on Windows) cancels the run (training.md §4.3:
  the current step finishes, and a checkpoint is written if configured); a second one ends the
  process at once with exit code 130, without writing a checkpoint. A Ctrl-C while the trainer is
  still being created makes `Engine::trainer` or `Engine::resume_trainer` return `Cancelled`: an
  error, exit code 1.
- Exit codes: `0` training completed, `1` an error (message and context on stderr, the error JSON
  with `--json`; also a cancel during creation), `2` a usage error, `4` cancelled (the outcome was
  still printed and the export written), `130` a second Ctrl-C.

C ABI (M7): `pp_engine_trainer`, `pp_engine_resume_trainer`, `pp_trainer_run`,
`pp_trainer_export`, `pp_trainer_info_json`, `pp_trainer_free`.

### 1.5 Pretrained models and text generation (M3)

Load a pretrained model from a GGUF file or a Hugging Face directory with a `.polyp` definition
([polyp-format.md](polyp-format.md)), and generate text with it in sessions
([pipelines.md §2](pipelines.md#2-task-text-generation)). The facade is a thin layer over
`polypous-polyp` (definitions, weight maps), `polypous-runtime` (plans, weights, sessions) and
`polypous-pipelines` (tokenizer, chat template, sampler, generation loop); behavior is specified
there, and this section gives the Rust and JSON surface.

```rust
use polypous::{CancellationToken, Engine, EngineConfig, LoadOptions, Message, ModelSource,
               TextEvent, TextRequest, TextSessionOptions};

let engine = Engine::new(EngineConfig::default())?;
let cancel = CancellationToken::new();
let model = engine.load(
    ModelSource::path("Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"),   // or an HF directory
    LoadOptions::default(),                                      // primary GPU; f32 compute; f16 KV cache
    &cancel,
    |event| eprintln!("{}", event.to_json()),                    // stage_started, definition_selected, …, loaded
)?;
let chat = model.text_generation()?;                             // UnsupportedOperation for another task
let session = chat.new_session(TextSessionOptions { max_context: Some(512), ..Default::default() })?;
let result = session.generate(
    TextRequest::chat(vec![Message::system("Be brief."), Message::user("Hello!")]),
    &cancel,
    |event| if let TextEvent::Token { text_delta, .. } = event { print!("{text_delta}") },
)?;
println!("\n{:?} ({} tokens)", result.finish_reason, result.usage.completion_tokens);
```

**Items.**

| Item | Behavior |
|---|---|
| `ModelSource` | Where a model's files are: `ModelSource::path(p)` (format `auto`), `ModelSource::gguf(p)`, `ModelSource::hf_dir(p)`. JSON below. Plain data |
| `LoadOptions` | Device, compute dtype, KV cache dtype, definition. JSON below |
| `DefinitionRef` | `{"id": "polypous.llama"}` (a registered definition) or `{"path": "my.polyp"}` (a file, used without registering it) |
| `Engine::load(source: ModelSource, options: LoadOptions, cancel: &CancellationToken, on_event: impl FnMut(LoadEvent)) -> Result<Model, Error>` | Loads a pretrained model in the order below. Blocking |
| `LoadEvent` | The load's events (below), a `#[non_exhaustive]` enum with `to_json()` |
| `Model` | §1.3's handle. A model loaded with `Engine::load` also has `text_generation()`; `info()` names its definition and task (below); `run` runs the pipeline's graph (stateless, §1.3: state given as values), which tests use for full logits; `save` is `UnsupportedOperation` in M3 (its params may be quantized); `close` frees the weights, returns what the model held on its device to the driver (§1.3, "What `close` returns"), and every session of the model fails with `InvalidInput` afterwards |
| `model.text_generation() -> Result<TextGeneration, Error>` | The task's handle. `UnsupportedOperation` if the model's task isn't `text-generation` (a model from `load_graph` has none) |
| `TextGeneration` | `Arc` handle: `Clone + Send + Sync + 'static`. Holds the tokenizer, chat template, sampler and defaults; shares the model's weights |
| `chat.new_session(options: TextSessionOptions) -> Result<TextSession, Error>` | Creates a session with its KV caches (pipelines.md §2.6.1). Blocking (allocation) |
| `chat.info() -> TextGenerationInfo` | Plain data (below) |
| `chat.tokenize(text: &str, add_special: bool) -> Result<Vec<u32>, Error>` | The tokenizer's `encode` (pipelines.md §2.3), special tokens parsed |
| `chat.detokenize(ids: &[u32]) -> Result<String, Error>` | The reply text of these ids (pipelines.md §2.3.5). An id ≥ `n_vocab` is `InvalidInput` |
| `chat.render_prompt(request: &TextRequest) -> Result<RenderedPrompt, Error>` | The prompt of a request without a session: `{"text": string or null, "tokens": [ids]}` (pipelines.md §2.2, including `parse_special_in_content`, §2.2.1; `text` is null for `prompt` requests and is the rendered text with the original contents). The request's errors as in `generate`, before any session |
| `TextSession` | `Arc` handle: `Clone + Send + Sync + 'static`; clones are the same session |
| `session.generate(request: TextRequest, cancel: &CancellationToken, on_event: impl FnMut(TextEvent)) -> Result<TextResult, Error>` | One request (pipelines.md §2.6). Blocking. Returns `Ok` also when cancelled (`finish_reason: "cancelled"`) |
| `session.reset()` | Empties the session (pipelines.md §2.6: tokens and caches, runtime.md §7.5). `InvalidInput` while `generate` runs |
| `session.info() -> TextSessionInfo` | `{"max_context", "tokens" (count), "kv_cache_dtype", "kv_cache_bytes"}` |
| `session.tokens() -> Vec<u32>` | The session tokens (pipelines.md §2.6) |
| `session.close()` | Frees the KV caches now (§2 rule 2). A running `generate` finishes first: `close` doesn't wait for it (so its callback may call `close`), and the caches are freed when it returns; later calls on any clone are `InvalidInput`; `info` still works (`tokens` and `kv_cache_bytes` 0 once the caches are freed). Idempotent |
| `TextSessionOptions` | JSON below |
| `TextRequest`, `Message`, `TextEvent`, `TextResult`, `RenderedPrompt`, `TextGenerationInfo`, `TextSessionInfo` | Plain data; JSON in pipelines.md §2.1, §2.7 and here. `TextRequest`'s `parse_special_in_content` (default `false`: special-token texts in message contents are plain text, the protection against special-token injection by end users; `true` parses them as llama.cpp and transformers do, pipelines.md §2.2.1). `from_json`/`to_json` where they are inputs, `to_json` everywhere |
| `Engine::register_polyp(path) -> Result<PolypRegistration, Error>` | Registers a `.polyp` file or the `*.polyp` files of a directory (polyp-format.md §7.3): all or nothing |
| `Engine::register_polyp_json(text: &str) -> Result<PolypRegistration, Error>` | Registers one definition from a string |
| `Engine::polyps() -> Vec<PolypInfo>` | The registered definitions: `{"id", "version", "name", "origin": "builtin" \| "registered", "file": path or null}`, sorted by id |
| `polypous::polyp::validate(file, options: &PolypValidateOptions) -> Result<PolypValidationReport, Error>` | Checks a definition file, optionally against a model (polyp-format.md §13). No `Engine` and no device needed. `Io` if a file can't be read; everything else is in the report |
| `polypous::polyp::validate_json(text: &str, options: &PolypValidateOptions) -> Result<PolypValidationReport, Error>` | The same for a definition given as a string |

Paths are `impl AsRef<Path>` (§2 rule 10). Every config, request, event and result is a serde type
whose JSON is the documented form; each function taking one is equivalent to taking its JSON (§2
rule 3). JSON objects that are inputs reject unknown fields; readers of outputs must accept new
fields, events and enum values.

**`ModelSource` JSON.** `{"path": "models/llama-3-8b", "format": "auto"}`. `format` is `"auto"`
(default), `"gguf"` or `"hf"`. `auto` is `hf` for a directory and `gguf` for a file whose first
four bytes are `GGUF`; anything else is `UnsupportedModel` ("unknown model format", `context.file`).

**`LoadOptions` JSON.** An object, every field optional, unknown fields rejected,
`from_json`/`to_json`:

| Field | Type, default | Meaning |
|---|---|---|
| `device` | device id (§1.2 JSON) or null, null | Null: the engine's primary GPU, or the CPU if there is none (as `GraphLoadOptions`, §1.3) |
| `compute_dtype` | `"f32"` \| `"f16"` \| `"bf16"`, `"f32"` | The compute dtype (graph-ir.md §2.2) |
| `kv_cache_dtype` | `"f16"` \| `"f32"` \| `"bf16"` \| `"compute"`, `"f16"` | The KV caches' dtype (graph-ir.md §3.1.2; `f16` is the M3 default, decided with the spike of #129). `"compute"` is the compute dtype. It is part of the instantiated graph (`@load.kv_cache_dtype`, polyp-format.md §5.6), so it is chosen per load, not per session. A dtype the device lacks is `UnsupportedOperation` |
| `definition` | `DefinitionRef` or null, null | Null: choose by `match` (polyp-format.md §7.2) |

**Loading.** `Engine::load` runs polyp-format.md §12 after a device check:

1. **Device** as in §1.3 step 1 (`BackendUnavailable`).
2. **Steps 1–7 of polyp-format.md §12:** open the source, choose the definition, hyperparameters
   and checks, instantiate, pipeline contract, components, resolve the weight map. No device
   memory is used and no tensor data is read.
3. **Plan** (runtime.md §1) and **upload the weights** (runtime.md §2) from the resolved weight map.
4. **Cancellation** is checked before each stage and, while uploading, after each param (the
   runtime reports each uploaded param to the facade). A cancelled load returns `Cancelled` and
   frees everything it loaded.

Details settled with #150 part A (owner decision on PR 232):
- The stages map to polyp-format.md §12 as: `open_source` step 1, `select_definition` step 2,
  `hyperparameters` step 3, `instantiate` steps 4 and 5 (instantiation, then the pipeline contract
  and its values), `components` step 6, `resolve_weights` step 7, `plan` step 8, `upload_weights`
  step 9. The device check comes before `open_source` and has no stage.
- A stage's `warning`s are sent before the next stage starts: the definition's (`unmapped_tensor`,
  `dequantized_weight`) and, after `components`, the tokenizer's (`eog_empty`,
  `special_token_ignored`) and the chat template's (`chat_template_error` for a model template that
  doesn't compile, `chat_template_fallback`, `no_chat_template`).
- `@load.index_dtype` is `i64` for a load (the graph's token inputs; not a load option).
- Definition diagnostics put in `context.file` the `.polyp` file when the definition has one (a
  registered file, or `DefinitionRef` `path`), else the model's path.
- `ModelInfo.params[].dtype` is the compute dtype, except a `transformer.rope` `freq_factors` param,
  which is `f32` (graph-ir.md §3.4.1). A model from `load_graph` reports its params' storage from
  its safetensors file and `quantized: false`.

**`LoadEvent` JSON**, in this order:

```jsonc
{"event": "stage_started", "stage": "open_source"}
    // stages in order: open_source, select_definition, hyperparameters, instantiate, components,
    // resolve_weights, plan, upload_weights; each at most once
{"event": "definition_selected", "id": "polypous.llama", "version": "1.0.0",
 "origin": "builtin", "file": null, "score": 1}      // origin: builtin | registered | file; score null when chosen by request
{"event": "warning", "code": "unmapped_tensor", "message": "…", "tensor": "blk.0.attn_rot_embd"}
    // codes: unmapped_tensor, dequantized_weight (polyp-format.md §10), no_chat_template,
    // chat_template_fallback, eog_empty, special_token_ignored (pipelines.md §2.3, §2.4); tensor may be null
{"event": "weights_progress", "param": "blk.1.attn_q.weight", "tensor": "blk.1.attn_q.weight",
 "params_done": 12, "params_total": 291, "bytes_done": 104857600, "bytes_total": 4920734720}
    // after each uploaded param, during upload_weights, once the param's buffers are checked
    // (runtime.md §2 step 9); param: the graph's name, tensor: the model file's (null if none)
{"event": "loaded", "info": { /* ModelInfo */ }}     // last, on success only
```

**`ModelInfo` JSON** (§1.3) gains, for every model: `definition` (`{"id", "version", "origin",
"file"}`, or null for `load_graph`), `task` (`"text-generation"`, `"graph"`, or null for
`load_graph`), and on each param `storage` (its storage dtype in the file: `"f32"`, `"f16"`,
`"bf16"`, `"q8_0"`, `"q4_k"`, `"q5_k"`, `"q6_k"` or a GGUF fallback type's lower-case name) and
`quantized` (bool: kept quantized on the device, graph-ir.md §2.2). In Rust the params are
`ParamSpec`s (`TensorSpec` plus `storage` and `quantized`); `definition` is `DefinitionInfo` and
`task` the enum `Task`.

**`TextSessionOptions` JSON.** An object, every field optional, unknown fields rejected:

| Field | Type, default | Meaning |
|---|---|---|
| `max_context` | integer or null, null | Context length in tokens, 1 … the definition's `context.limit` (polyp-format.md §11.2). Null: the definition's `context.default` |
| `context_overflow` | `"error"` \| `"truncate_oldest"`, `"error"` | pipelines.md §2.6.2 |
| `prefill_chunk` | integer 1–65,536, 512 | Most prompt tokens per graph call (pipelines.md §2.6.4) |

**`TextGenerationInfo` JSON:**

```jsonc
{
  "tokenizer": "gguf",                    // or "hf_json"
  "n_vocab": 128256,
  "bos": {"id": 128000, "text": "<|begin_of_text|>"},  // or null
  "eos": {"id": 128009, "text": "<|eot_id|>"},         // or null
  "add_bos": true, "add_eos": false,
  "eog": [128001, 128008, 128009],        // sorted
  "chat_template": "model",               // "model", "fallback" (the .polyp's fallback template), "inline" or null (none)
  "context": {"limit": 8192, "default": 4096},
  "defaults": {"max_tokens": null, "temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
               "repeat_penalty": 1.0, "repeat_last_n": 64}   // after the .polyp defaults
}
```

**`PolypRegistration` JSON.** `{"registered": [{"id", "version", "file", "replaced": version or
null}], "skipped": [{"id", "version", "file", "reason"}]}` (polyp-format.md §7.3; `file` is null
for `register_polyp_json`).

**`PolypValidateOptions` JSON.** `{"weights": ModelSource or null, "compute_dtype": "f32",
"kv_cache_dtype": "f16", "index_dtype": "i64"}`: every field optional, unknown fields rejected;
the dtypes are the `@load` values of polyp-format.md §5.6.

**`PolypValidationReport` JSON.**

```jsonc
{
  "valid": false,                          // true iff no diagnostic has severity "error"
  "diagnostics": [ /* polyp-format.md §3.4, in the order the checks ran */ ],
  "definition": {"id": "polypous.llama", "version": "1.0.0"},   // null if the header didn't parse
  "model": {                               // null without weights, or if the checks stopped before them
    "source": {"path": "…", "format": "gguf"},
    "matched": true,                       // whether `match` selects this model (polyp-format.md §13)
    "hyperparameters": {"n_layers": 32, "hidden": 4096, "rope_style": "interleaved"},
    "graphs": [{"name": "decoder", "params": 291, "nodes": 21}],
    "weights": {"tensors_mapped": 291, "tensors_unmapped": 0,
                "bytes_by_storage": {"q4_k": 3992977408, "q6_k": 865075200, "f32": 1081344},
                "dequantized": []}         // params with a host transform on a quantized tensor
  }
}
```

**Errors.** `message` is `Could not load the model: …`, `Could not create the session: …`,
`Text generation failed: …` or `Could not register the definition: …` followed by the description;
`context.operation` is `engine_load`, `model_text_generation`, `text_new_session`,
`text_generate`, `engine_register_polyp` or `polyp_validate`. Definition diagnostics put their
pointer in `context.pointer`, the `.polyp` file in `context.file` and every diagnostic in
`context.details`, like invalid graphs (§1.3).

| Failure | Kind | Context |
|---|---|---|
| Device unknown, unavailable or not compiled in | `BackendUnavailable` | `device` |
| A model file or the `.polyp` can't be read | `Io` | `file` |
| Unknown model format | `UnsupportedModel` | `file` |
| A malformed GGUF header or safetensors header | `InvalidInput` | `file` |
| A malformed, oversized or missing JSON file of an HF directory (`config.json`, the index; polyp-format.md §6.2: `metadata_type`, `metadata_missing`) | `UnsupportedModel` (owner decision on PR 232) | `file` (the directory), `pointer`, `details` |
| A GGUF file Polypous doesn't support rather than a broken one: a version other than 2 and 3, a big-endian file, an unknown ggml type id, a split file (formats.md §2.4: `UnsupportedVersion`, `BigEndian`, `UnknownGgmlType`, `SplitFile`) | `UnsupportedModel` | `file`, `tensor` (unknown type id) |
| A weight stored in a type that can't be loaded: `Q8_1`, `Q8_K`, `Q1_0`, `Q2_0`, `F8_E4M3`, `F64` (runtime.md §2 step 2, quantization.md §1) | `UnsupportedModel` | `tensor` (the file's tensor name), `file`: found when the weight map is resolved (`unsupported_weight_dtype`, polyp-format.md §10.6), `file` follows the rule for definition diagnostics of "Details settled with #150 part A" above; found by the runtime while uploading, `file` is the model file holding the tensor |
| The definition is invalid; ambiguous or unknown definition; registration failures | `InvalidInput` (polyp-format.md §3.4) | `file`, `pointer`, `details` |
| No definition matches; the model doesn't fit the definition (metadata, checks, instantiated graph, tensors, dtypes, shapes, tokenizer, chat template); the definition needs a newer Polypous | `UnsupportedModel` (polyp-format.md §3.4) | `file`, `pointer`, `tensor`, `details` |
| Compute, KV cache or value dtype unsupported by the device | `UnsupportedOperation` | `device`, `node` |
| A weight or a session's KV cache too large for the device, or out of memory | `OutOfMemory` | `tensor`, `device`. A device that runs out of memory while the weights upload ends `Engine::load` with this error, naming the param's file tensor, after each param's buffer check (runtime.md §2 step 9, #240), and frees what was uploaded |
| `text_generation()` on a model of another task; `save` on a definition-loaded model | `UnsupportedOperation` | |
| `max_context` or `prefill_chunk` out of range | `InvalidInput` | |
| Text generation | pipelines.md §2.8 | |
| Cancelled while loading | `Cancelled` | |
| A model, session or engine used after `close()` | `InvalidInput` | |
| A blocking wait on the device ran past `device_timeout_ms`, or failed as on a lost device, in a load, `new_session`, `generate` or `reset` (placement.md §1) | `Backend` | `device` |
| A load, session or call on a device that stopped responding earlier in the process | `BackendUnavailable` | `device` |

Details settled with #150 part B (owner decision on PR 233):
- **Closing.** `Model::close` frees the weights (and returns what the model held to the driver,
  §1.3 "What `close` returns") and, at the same time, every session's KV caches:
  each `TextGeneration` and `TextSession` of the model drops its hold on the runtime model and
  each session is closed. A `generate` running at that moment (also one whose callback calls
  `close`) finishes first; the weights and its caches are freed when it returns. Afterwards every
  call on those handles is `InvalidInput` ("the model was closed"), except `chat.info()` (its data
  is kept) and `session.info()`/`session.tokens()` (`tokens` and `kv_cache_bytes` 0, no tokens).
  The tokenizer and chat template are freed with the last handle. `text_generation()` after
  `close` is `InvalidInput` too; a handle created while `close` runs is either refused or released
  by it.
- **The other calls' errors.** `context.operation` and message prefix: `model_text_generation`
  uses `Text generation failed: …`; `chat.tokenize` `text_tokenize`, `Could not tokenize the text:
  …`; `chat.detokenize` `text_detokenize`, `Could not detokenize the ids: …` (an id ≥ `n_vocab`
  has `context.pointer` `/<index>`); `chat.render_prompt` `text_render_prompt`, `Could not render
  the prompt: …`; `session.reset` `text_session_reset`, `Could not reset the session: …`. After the
  prefix, a pipeline message's leading `The` is lowercased (`Text generation failed: the session
  is busy.`). A pipeline error's diagnostic code (`chat_template_error`, `unsupported_tokenizer`)
  starts `context.details` (`chat_template_error: …`).
- **The input types are the facade's own** (lead's decision, as `training.rs` does in M2):
  `TextRequest`, `TextSessionOptions` and `RenderedPrompt` are `polypous` types with the same public
  fields and the same JSON as `polypous-pipelines`' (a test checks the JSON byte for byte both
  ways), converting to and from them, so that no public facade path returns `PipelineError`.
  `TextRequest::from_json` (`text_request_from_json`, `The request is not valid: …`),
  `TextRequest::validate` (`text_request_validate`, same prefix) and `TextSessionOptions::from_json`
  (`text_session_options_from_json`, `The session options are not valid: …`) return
  `polypous::Error`; `RenderedPrompt` is an output and has `to_json` only. The other plain-data
  types (`Message`, `TextInput`, `TextEvent`, `TextResult`, `TextGenerationInfo`,
  `TextSessionInfo` and the nested ones) have no fallible method and are re-exported unchanged
  (owner decision D3 of #149).
- `TextGenerationInfo.eog` is sorted without duplicates; `chat_template` is null when the model
  has no usable template and no fallback.

**Wrapper rules (§2).** Checked item by item: no public type has generics or lifetimes (callbacks
are `impl FnMut` arguments, not type parameters); `Engine`, `Model`, `TextGeneration` and
`TextSession` are `Arc` handles, `Send + Sync + 'static`, freed on the last drop, with `close()` on
`Model` (the weights) and `TextSession` (the KV caches), which hold the large resources
(`TextGeneration`'s tokenizer and template are freed with the last handle or session using them); every
config, request, event and result is plain serde data with a documented JSON form, and its
functions are equivalent to their JSON; no tensor crosses the boundary except as `TensorData`
(`Model::run`); every long call (`load`, `new_session`, `generate`) blocks, reports through a
callback and takes a `CancellationToken` where it can take long (`new_session` only allocates);
callbacks come in order, never concurrently for one call, and calling back into the same session
from its callback is the "busy" error; errors are `polypous::Error` with the existing kinds (no new
kind); panics are caught at the boundary; the registry is per `Engine` (no global state); strings
are UTF-8 and paths `impl AsRef<Path>`.

**Threading.** `generate` blocks the calling thread; the work runs on Polypous's threads and the
callback runs on the calling thread or a worker thread (§4). One `generate` at a time per session;
sessions of one model may generate at the same time (they share the weights, runtime.md §7).

**CLI.**

```text
polyp validate <file.polyp> [--weights <model>] [--compute-dtype D] [--kv-cache-dtype D] [--json]
polyp generate <model> [--definition ID | --polyp FILE]
               (--prompt TEXT | --user TEXT [--system TEXT] | --messages FILE) [--parse-special-in-content]
               [--max-tokens N] [--temperature T] [--top-k K] [--top-p P] [--min-p P]
               [--repeat-penalty R] [--repeat-last-n N] [--seed S] [--stop TEXT]...
               [--max-context N] [--context-overflow error|truncate_oldest] [--prefill-chunk N]
               [--device ID] [--compute-dtype D] [--kv-cache-dtype D] [--json]
```

- **`polyp validate`** calls `polyp::validate` (`--weights` sets `PolypValidateOptions::weights`
  with format `auto`). Output: one line per diagnostic (`error`/`warning`, code, pointer, message,
  and graph, node or tensor when set), then `valid` or `invalid` with the counts; with `--weights`
  and a valid result also the definition, the hyperparameters and the weight summary. With
  `--json`, the `PolypValidationReport` JSON. Exit codes: `0` valid (warnings allowed), `1` an error
  (a file can't be read: message and context on stderr, the error JSON with `--json`), `2` a usage
  error, `3` invalid.
- **`polyp generate`** loads `<model>` with `Engine::load` (`ModelSource::path`; `--definition`
  sets `LoadOptions::definition` to an id, `--polyp` to a file; `--device`, `--compute-dtype`,
  `--kv-cache-dtype` the other fields), creates one session (`--max-context`,
  `--context-overflow`, `--prefill-chunk`) and runs one request: `--prompt` is a `prompt` request;
  `--user` a `messages` request with an optional `--system` message first; `--messages` reads a
  JSON array of messages from a file (≤ 4 MiB). Exactly one of the three is a usage error
  otherwise, as is `--system` without `--user`. `--parse-special-in-content` sets
  `parse_special_in_content: true` (pipelines.md §2.2.1; a usage error with `--prompt`). The
  sampling options set the request's fields (absent ones take the defaults); a value the request
  rejects, such as `--temperature` above `0` and below `1e-6` (pipelines.md §2.1: `0` or
  `1e-6`–`100`), is an `InvalidInput` error after loading (exit code 1).
  - Output: load progress on stderr (each stage, and the weights' percentage); the text on stdout,
    each `text_delta` written and flushed as it arrives, then a newline; a summary on stderr
    (finish reason and stop, prompt and cached tokens, generated tokens, tokens per second, the
    seed). With `--json`: every load event and text event as one JSON line on stdout (JSON Lines),
    `finished` last.
  - The first Ctrl-C (SIGINT; Ctrl-C or Ctrl-Break on Windows) cancels: during loading,
    `Engine::load` returns `Cancelled` (an error, exit code 1); during generation, the current
    token finishes and the result is printed. A second Ctrl-C ends the process at once with exit
    code 130.
  - Exit codes: `0` finished with `stop`, `length` or `context_full`; `1` an error (message and
    context on stderr, the error JSON with `--json`); `2` a usage error; `4` cancelled during
    generation; `130` a second Ctrl-C.
  - Details settled with #150 part B (owner decision on PR 233): with `--json`, an error's JSON
    goes to stderr (as for `polyp train`), so stdout stays JSON Lines; `--messages` is read and its
    messages checked before loading (a file that can't be read is `Io`, one over 4 MiB, not JSON
    or not an array of messages `InvalidInput`, `context.file`; exit code 1); the sampling options
    and `--stop` are checked by the request after loading. The load progress is one line per stage
    (`load: <stage>`), the definition (`definition: <id> <version> (<origin>)`), each warning
    (`warning: <code>: <message>`) and the weights every 10% (`load: weights 40% (12/32 params)`);
    the summary is one line, `finished: <reason>; prompt N tokens (C cached), generated M tokens,
    T tokens/s, seed S`. Numbers that don't parse (`--max-tokens ten`) and an unknown
    `--context-overflow`, `--compute-dtype`, `--kv-cache-dtype` or `--device` are usage errors.
  - The M3 exit check (owner decisions D1–D4) runs, for example, `polyp generate <Q4_K_M file>
    --user "<prompt>" --temperature 0 --max-tokens 32 --max-context 512 --device cuda:0`.

C ABI (M7): `pp_engine_load`, `pp_model_text_generation`, `pp_text_session_new`,
`pp_text_generate`, `pp_text_session_reset`, `pp_text_session_free`, `pp_engine_register_polyp`,
`pp_polyp_validate`, with JSON for every config, event and result.

## 4. Events and threading

- Polypous runs heavy work on its own thread pool. The calling thread blocks until the operation
  finishes, and callbacks run on the calling thread *or* a worker thread (unspecified). Wrappers
  must marshal them to their event loop (for Node.js: N-API thread-safe functions).
- Within one call, events arrive in order, never concurrently, and a `Finished`-type event (or an
  error return) is always the last thing that happens: `finished` for training (training.md §4.2),
  `loaded` for `Engine::load`, `finished` for `TextSession::generate` (pipelines.md §2.7).
- A callback must not call into the object whose call is running (the same trainer or session):
  that call fails with `InvalidInput` (§2 rule 6). Other objects may be used.
- Load events (§1.5): `stage_started` per stage in order, `definition_selected` after
  `select_definition`, `warning`s at the stage that finds them, `weights_progress` during
  `upload_weights`, `loaded` last. Text events (pipelines.md §2.7): `prompt_processed`, then
  `token` per emitted token, then `finished`.

## 5. Notes for wrapper authors (Electron)

Wrappers are out of scope for this repository, but must be easy to write. A guide will cover:
- building a Node addon with `napi-rs` over the Rust API (simplest) or over the C ABI (any language)
- running inference outside the renderer process (main or utility process)
- selecting backends via cargo features when building, so CUDA support does not require a CUDA
  installation on end-user machines (libraries load at runtime, with fallback)
- shipping `.polyp` files: built-ins are embedded, and extras are registered at runtime
- shipping the `polypous-probe` executable next to the Polypous library, signed like the app and
  outside the `asar` archive ([ADR-0013](../adr/0013-crash-safe-device-probing.md))

## 6. Stability

Before 1.0, the API may change between minor versions, and changes go in `CHANGELOG.md`. The JSON
shapes of configs, requests and events are treated as more stable than the Rust API, because wrappers depend on them.
