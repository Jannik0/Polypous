# Spec: Model File Formats

**Status:** §1 (safetensors) implemented in M1 ([#37](https://github.com/Jannik0/Polypous/issues/37)).
§2 (GGUF) specified for M3 ([#136](https://github.com/Jannik0/Polypous/issues/136)) and implemented
([#141](https://github.com/Jannik0/Polypous/issues/141)). **Crate:** `polypous-formats`
**Decisions:** [ADR-0006](../adr/0006-polyp-files-are-data-only.md) (weights are data only),
[ADR-0010](../adr/0010-mit-license.md) (dependency licenses)

`polypous-formats` reads model weight files and writes safetensors files. It is pure Rust: no Burn,
no GPU dependency and no dependency on other Polypous crates ([architecture.md §2](../architecture.md#2-crates)).
Converting a tensor view into a backend tensor is the runtime's job (#44), not this crate's.

**Every model file is untrusted input.** The readers validate the whole header before they expose
any tensor, use checked arithmetic for every offset and size (also when converting `u64` to a 32-bit
`usize`), check sizes before they allocate, and never panic on malformed input.

## 1. safetensors

Format reference: the [safetensors format](https://github.com/huggingface/safetensors#format) and its
reference implementation (the `safetensors` crate, checked against version 0.8.0). A file is:

```
[ 8 bytes: N, u64 little-endian ][ N bytes: JSON header, UTF-8 ][ data buffer: rest of the file ]
```

The header is a JSON object. Every key except `__metadata__` names a tensor:

```json
{
  "__metadata__": { "format": "pt" },
  "model.embed.weight": { "dtype": "F16", "shape": [32000, 4096], "data_offsets": [0, 262144000] }
}
```

`data_offsets` are `[begin, end)` byte offsets relative to the start of the data buffer. Tensor data
is little-endian, row-major (C order). A shape of `[]` is a scalar with one element.

### 1.1 Data types

Every dtype the format defines today (upstream 0.8.0 `Dtype`) is recognized: a file with any of them
opens, and the tensor's dtype, shape and bytes are visible. Only the dtypes in the "Readable as values"
column can be decoded to numbers through `TensorView::values` / `to_f32_vec`. The others return
`ErrorKind::UnsupportedDtype` there, which names the dtype. A dtype name the format does not define
is rejected when the file is opened (`ErrorKind::UnknownDtype`).

| Header name | `Dtype` | Bits per element | Readable as values |
|---|---|---|---|
| `BOOL` | `Bool` | 8 | yes: `TensorValues::Bool` (bytes must be 0 or 1) |
| `U8` | `U8` | 8 | no |
| `I8` | `I8` | 8 | no |
| `I16` | `I16` | 16 | no |
| `U16` | `U16` | 16 | no |
| `F16` | `F16` | 16 | yes: `TensorValues::F16` (IEEE binary16 bit patterns), `to_f32_vec` |
| `BF16` | `BF16` | 16 | yes: `TensorValues::BF16` (bfloat16 bit patterns), `to_f32_vec` |
| `I32` | `I32` | 32 | yes: `TensorValues::I32` |
| `U32` | `U32` | 32 | no |
| `F32` | `F32` | 32 | yes: `TensorValues::F32`, `to_f32_vec` |
| `F64` | `F64` | 64 | no |
| `I64` | `I64` | 64 | yes: `TensorValues::I64` |
| `U64` | `U64` | 64 | no |
| `C64` | `C64` | 64 (two `f32`) | no |
| `F8_E5M2` | `F8E5M2` | 8 | no |
| `F8_E4M3` | `F8E4M3` | 8 | no |
| `F8_E4M3FNUZ` | `F8E4M3Fnuz` | 8 | no |
| `F8_E5M2FNUZ` | `F8E5M2Fnuz` | 8 | no |
| `F8_E8M0` | `F8E8M0` | 8 | no |
| `F6_E2M3` | `F6E2M3` | 6 | no |
| `F6_E3M2` | `F6E3M2` | 6 | no |
| `F4` | `F4` | 4 | no |

Sub-byte dtypes (`F4`, `F6_*`) are packed: a tensor's byte size is `numel × bits / 8`, and
`numel × bits` must be a multiple of 8 (as in the reference implementation).

`to_f32_vec` widens `F16` and `BF16` to `f32` exactly (every binary16 and bfloat16 value, including
subnormals, infinities and signed zeros, is representable in `f32`; NaN stays NaN). F16 and BF16 values
are returned as bit patterns (`u16`) in `TensorValues` so that no precision is lost and no extra
dependency is needed for a half-precision type.

Values are decoded from little-endian bytes independent of the host's endianness, and independent
of the alignment of the data in the file (decoding copies). Views give the raw bytes without copying.

### 1.2 Validation (reader)

The reader rejects a file unless all of the following hold. The column "Reference" compares with the
reference implementation.

| # | Rule | `ErrorKind` | Reference |
|---|---|---|---|
| 1 | The file is at least 8 bytes long | `FileTooSmall` | same |
| 2 | `N ≤ 100_000_000` (`MAX_HEADER_LEN`) | `HeaderTooLarge` | same limit |
| 3 | `8 + N ≤ file length` | `HeaderOutOfBounds` | same |
| 4 | The header is valid UTF-8 | `HeaderNotUtf8` | same |
| 5 | The header is valid JSON, a single object, optionally followed by whitespace (writers pad with spaces) | `InvalidHeader` | same |
| 6 | `__metadata__`, if present, is an object of string to string | `InvalidMetadata` | same |
| 7 | Every other value is an object with `dtype` (string), `shape` (array of non-negative integers) and `data_offsets` (array of exactly two non-negative integers); unknown fields are ignored | `InvalidHeader` | same |
| 8 | No key appears twice, neither in the header, in `__metadata__` nor inside a tensor entry | `DuplicateKey` | **stricter**: the reference keeps the last duplicate silently |
| 9 | `dtype` is a name from §1.1 | `UnknownDtype` | same |
| 10 | A shape has at most 64 dimensions (`MAX_RANK`) | `RankTooLarge` | **stricter**: the reference has no limit |
| 11 | Every number fits in `usize`; `numel = product(shape)` and `numel × bits` don't overflow | `SizeOverflow` | same (with `usize`) |
| 12 | `numel × bits` is a multiple of 8 | `PartialByte` | same |
| 13 | `begin ≤ end` and `end − begin = numel × bits / 8` | `LengthMismatch` (or `InvalidOffsets` if `begin > end`) | same |
| 14 | Sorted by `data_offsets`, the tensors are **contiguous**: the first begins at 0 and each begins where the previous one ends, so they don't overlap and leave no holes | `NonContiguous` | same |
| 15 | The last tensor ends exactly at the end of the file (no trailing bytes); with no tensors, the data buffer is empty | `DataLengthMismatch` | same |

Notes:

- Zero-element tensors (a dimension of 0) are allowed. They have `begin = end`, and several of them
  may share an offset.
- The header length `N` does not need to be a multiple of 8 when reading (writers pad it, readers
  don't require it), as in the reference.
- Tensor names may be any string, including the empty string. `__metadata__` is never a tensor name.
- JSON nesting depth is bounded by `serde_json`'s recursion limit (128); deeper input is rejected as
  `InvalidHeader`.
- Memory while parsing is proportional to the header size, which rule 2 bounds. The data buffer is
  never copied when the file is memory-mapped.

### 1.3 API

Module `polypous_formats::safetensors`. All fallible functions return `Result<T, Error>`.

```rust
// Opening and reading
SafetensorsFile::open(path) -> Result<SafetensorsFile>       // mmap; copy fallback, see §1.4
SafetensorsFile::from_bytes(Vec<u8>) -> Result<SafetensorsFile> // owned buffer (tests, in-memory data)
file.path() -> Option<&Path>
file.is_memory_mapped() -> bool
file.metadata() -> &BTreeMap<String, String>                   // `__metadata__`, empty if absent
file.len() / file.is_empty()                                   // number of tensors
file.names() -> impl Iterator<Item = &str>                     // sorted by name
file.contains(name) -> bool
file.info(name) -> Option<&TensorInfo>                         // dtype, shape, data_offsets
file.tensor(name) -> Result<TensorView<'_>>                    // TensorNotFound if absent

TensorView: name(), info(), dtype(), shape(), numel(), data() -> &[u8]  // borrowed, no copy
            values() -> Result<TensorValues>                    // F32/F16/BF16/I64/I32/BOOL
            to_f32_vec() -> Result<Vec<f32>>                    // F32/F16/BF16
TensorValues: F32(Vec<f32>) | F16(Vec<u16>) | BF16(Vec<u16>) | I64(Vec<i64>) | I32(Vec<i32>) | Bool(Vec<bool>)
f16_to_f32(u16) -> f32, bf16_to_f32(u16) -> f32

// Sharded checkpoints (§1.5)
ShardedSafetensors::open(index_path) -> Result<ShardedSafetensors>
sharded.names() / len() / is_empty() / contains(name) / info(name) / tensor(name)
sharded.shard_of(name) -> Option<&str>                        // shard file name
sharded.shards() -> impl Iterator<Item = &SafetensorsFile>
sharded.total_size() -> Option<u64>                            // index `metadata.total_size`

// Writing (§1.6)
WriteTensor::new(dtype, shape: &[usize], data: &[u8]) -> Result<WriteTensor<'_>>
serialize(tensors, metadata) -> Result<Vec<u8>>
write(writer, tensors, metadata) -> Result<()>
write_file(path, tensors, metadata) -> Result<()>
//   tensors: IntoIterator<Item = (impl Into<String>, WriteTensor)>, metadata: &BTreeMap<String, String>
```

**Errors.** `Error` carries an `ErrorKind` (a `#[non_exhaustive]` enum, one variant per rule above
plus `Io`, `FileTooLarge`, `TensorNotFound`, `UnsupportedDtype`, `InvalidBoolValue`,
`AllocationFailed` (decoding values reports a failed allocation instead of aborting), the shard rules
of §1.5 and the writer rules of §1.6) and, where known, the file path (`Error::path`) and the tensor name
(`Error::tensor`), so the runtime can report "file X, tensor Y: reason". Its `Display` includes both.

### 1.4 Memory mapping

`SafetensorsFile::open` maps the file read-only with `memmap2`. This is the crate's only `unsafe`
code, in one function. **Assumption:** the file is not modified or truncated by anyone while it is
mapped. If another process changes it, views can see changed bytes; if it truncates it, accessing a
view can crash the process (`SIGBUS` on Unix). This is the same contract as every mmap-based model
loader, and Polypous's own writer never modifies a file in place (§1.6). On Windows a mapped file can't
be replaced or deleted until the `SafetensorsFile` (and every shard that maps it) is dropped.

**Copy fallback:** if the mapping fails (for example on a file system that doesn't support it), the
file is read into memory instead, after checking that its length fits in `usize`.
`is_memory_mapped()` tells which happened. An empty file is not mapped; it fails rule 1.

### 1.5 Sharded checkpoints

A sharded checkpoint is a `*.safetensors.index.json` file in the Hugging Face layout next to its shards:

```json
{
  "metadata": { "total_size": 28966928384 },
  "weight_map": {
    "lm_head.weight": "model-00002-of-00002.safetensors",
    "model.embed_tokens.weight": "model-00001-of-00002.safetensors"
  }
}
```

`ShardedSafetensors::open(index_path)` rejects the checkpoint unless:

| Rule | `ErrorKind` |
|---|---|
| The index file is at most 64 MiB (`MAX_INDEX_LEN`, 67 108 864 bytes; real indices are well under 10 MB). Checked before reading, and the read itself is bounded | `IndexTooLarge` |
| It is valid UTF-8 JSON: an object with a `weight_map` object of string to string, and optionally a `metadata` object; other top-level keys are ignored; no duplicate keys | `InvalidIndex`, `DuplicateKey` |
| Each shard path is a **plain file name** in the index's directory: not empty, no `/` or `\`, not `.` or `..`, no `:` (Windows drive or stream syntax), no NUL | `InvalidShardPath` |
| Each shard is a valid safetensors file (§1.2), opened **once** however many tensors it holds | as §1.2, with the shard's path |
| Every tensor in `weight_map` exists in the shard it is mapped to | `MissingInShard` |
| No tensor is present in more than one shard: a tensor found in a shard other than the one `weight_map` maps it to is rejected | `InMultipleShards` |
| Every tensor of every shard is listed in `weight_map` | `UnlistedInShard` |

`metadata.total_size` is exposed if it is a non-negative integer, but not checked against the shard
sizes (writers don't compute it consistently). Other `metadata` entries are ignored. The shards'
own `__metadata__` stays available through `shards()`.

Stricter than the reference loaders (transformers): subdirectories in shard paths aren't allowed, and
an unlisted tensor in a shard is an error rather than ignored. Hugging Face writers never produce
either; refusing them keeps every byte of the checkpoint accounted for. Symbolic links are followed as
the operating system resolves them: a link inside the model directory is the user's own choice.

### 1.6 Writer

`serialize`, `write` and `write_file` take named tensors (dtype, shape, little-endian bytes) and
`__metadata__` entries, and produce a file that the reader of §1.2 and the reference implementation
accept:

- Tensors are ordered by **descending element alignment, then by name** (byte-wise), in both the
  header and the data buffer (the reference sorts by its dtype order, descending, for the same
  reason). The alignment is the element size in bytes (8, 4, 2, 1); 1-byte and sub-byte dtypes
  (`F4`, `F6_*`) both count as 1. The output depends only on the input set, not on its order.
  Offsets are contiguous from 0.
- The header lists `__metadata__` first (omitted when empty), then the tensors in output order, as
  compact JSON. Each tensor entry is `{"dtype":…,"shape":[…],"data_offsets":[b,e]}`.
- The header is padded with spaces (`0x20`) to a multiple of 8 bytes, so the data buffer starts at an
  8-byte aligned file offset, as the reference does. Since element sizes are powers of two and
  larger ones come first, **every tensor's file offset is a multiple of its element size**, which
  zero-copy loading and disk streaming rely on. The reader still doesn't assume alignment in files
  from other writers (§1.1 decodes by copying).
- Rejected input: a duplicate tensor name or the name `__metadata__` (`DuplicateKey`), data whose
  length isn't `numel × bits / 8` (`LengthMismatch`, checked by `WriteTensor::new`), and a header
  larger than `MAX_HEADER_LEN` (`HeaderTooLarge`).
- `write_file` writes to a new temporary file next to the target (`create_new`) and renames it over
  the target, so an existing file that is still mapped somewhere is never truncated in place. On
  Windows the rename fails while the target is mapped; drop the reader first. The temporary file is
  removed on error.

## 2. GGUF

Format references, read at these versions (Polypous files may link them; the reader's behavior is
defined here, not by them):
- the GGUF description in ggml's [`docs/gguf.md`](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md);
- llama.cpp's ggml at commit `75bfc7d` (2026-12-01, the commit graph-ir.md §3.4 cites):
  [`ggml/include/gguf.h`](https://github.com/ggml-org/llama.cpp/blob/75bfc7de2e3ef91254aae7dac51a382465b66e76/ggml/include/gguf.h)
  and [`ggml/src/gguf.cpp`](https://github.com/ggml-org/llama.cpp/blob/75bfc7de2e3ef91254aae7dac51a382465b66e76/ggml/src/gguf.cpp)
  (the reference reader: `gguf_init_from_reader`), `ggml/include/ggml.h` (`enum ggml_type`),
  `ggml/src/ggml.c` (`type_traits`: block size and bytes per block) and `ggml/src/ggml-common.h`
  (the `block_*` structs);
- gguf-py 0.19.0 (PyPI `gguf`, MIT; the pin of the generators, [testing-strategy.md §3.12](../testing-strategy.md#312-quantized-blocks-and-gguf-files-m3)):
  `gguf/constants.py` (`GGUFValueType`, `GGMLQuantizationType`, `GGML_QUANT_SIZES`),
  `gguf/gguf_reader.py`, `gguf/gguf_writer.py`.

**Versions 2 and 3** are read. They have the same little-endian layout (version 3 only added
big-endian files, which are rejected, §2.4 rule 3); version 1 (32-bit counts) is rejected, as by
llama.cpp. A file is one model: split GGUF files are not supported in v1 (rule 13).

### 2.1 Layout

All integers and floats are **little-endian**. A string is a `u64` byte length `n` followed by `n`
bytes of UTF-8, without a terminator. A file is:

```
[ magic: 4 bytes "GGUF" (0x47 0x47 0x55 0x46) ]
[ version: u32 ]                                  2 or 3
[ tensor_count: u64 ]
[ metadata_kv_count: u64 ]
[ metadata_kv_count × key-value pair ]            §2.3
[ tensor_count × tensor info ]                    below
[ padding: 0 to alignment − 1 bytes ]             only if tensor_count > 0
[ data section: tensor data, each tensor's start padded to the alignment ]
```

A **key-value pair** is the key (a string), the value type (`u32`, §2.3) and the value. A **tensor
info** is:

| Field | Type | Meaning |
|---|---|---|
| `name` | string | The tensor's name, unique in the file |
| `n_dims` | `u32` | Number of dims, 0 to 4 |
| `ne` | `n_dims × u64` | The dims, **innermost first** (ggml's `ne[0]` is the row length) |
| `type` | `u32` | The ggml type id (§2.2) |
| `offset` | `u64` | Start of the tensor's data, relative to the start of the data section |

**Alignment.** `alignment` is the value of the metadata key `general.alignment` (`UINT32`, rule 12)
if present, else **32**. File offsets (`header_end`, `data_offset`, byte ranges) count from byte 0
of the file; a tensor info's `offset` counts from `data_offset`.

**Data offset.** `header_end` is the file offset just after the last tensor info. If
`tensor_count > 0`, the data section starts at `data_offset = header_end` rounded up to a multiple
of `alignment`; the padding bytes are not checked (writers write zeros). If `tensor_count = 0`
there is no data section and the file may end at `header_end` (llama.cpp's vocabulary files do;
gguf-py's writer pads it to the alignment, and both are accepted); `data_offset` is then
`header_end`.

**Shapes.** The reader gives each tensor's shape in **graph order**, outermost first: `shape =
reverse(ne)`, as safetensors and the graph IR do. `token_embd.weight` with `ne = [4096, 128256]` has
shape `[128256, 4096]`: 128,256 rows of 4,096 elements. With `n_dims = 0` the shape is `[]` (one
element, as llama.cpp). `numel` is the product of the dims (1 for `[]`).

**Data.** A tensor of ggml type `t` (§2.2) with block size `B` and `S` bytes per block is stored as
whole blocks along the row (the last dim of the shape, `ne[0]`), rows one after another (row-major):
its byte size is `nbytes = (numel / B) · S`, which rule 18 makes exact. Its data is the file range
`[data_offset + offset, data_offset + offset + nbytes)`. Element types (`B = 1`) are plain
little-endian arrays. Block types are ggml's `block_*` structs, byte for byte
([quantization.md §2](quantization.md#2-block-layouts)).

### 2.2 ggml types

Every type id that ggml defines at the pinned commit is **known**: a file whose tensors have any of
them opens, and every tensor's type, shape and byte range are visible (rules 18 and 19 need the
block geometry to check the byte range). The column "As a weight" says what the runtime does with it
([runtime.md §2](runtime.md#2-weights) step 2, [quantization.md §1](quantization.md#1-scope)); the
reader itself never interprets block contents.

| Id | Type | Block size `B` | Bytes per block `S` | As a weight | Readable as values (§2.5) |
|---|---|---|---|---|---|
| 0 | `F32` | 1 | 4 | float | `F32`, `to_f32_vec` |
| 1 | `F16` | 1 | 2 | float | `F16` (bit patterns), `to_f32_vec` |
| 2 | `Q4_0` | 32 | 18 | fallback | no |
| 3 | `Q4_1` | 32 | 20 | fallback | no |
| 6 | `Q5_0` | 32 | 22 | fallback | no |
| 7 | `Q5_1` | 32 | 24 | fallback | no |
| 8 | `Q8_0` | 32 | 34 | **native** | no |
| 9 | `Q8_1` | 32 | 36 | unsupported | no |
| 10 | `Q2_K` | 256 | 84 | fallback | no |
| 11 | `Q3_K` | 256 | 110 | fallback | no |
| 12 | `Q4_K` | 256 | 144 | **native** | no |
| 13 | `Q5_K` | 256 | 176 | **native** | no |
| 14 | `Q6_K` | 256 | 210 | **native** | no |
| 15 | `Q8_K` | 256 | 292 | unsupported | no |
| 16 | `IQ2_XXS` | 256 | 66 | fallback | no |
| 17 | `IQ2_XS` | 256 | 74 | fallback | no |
| 18 | `IQ3_XXS` | 256 | 98 | fallback | no |
| 19 | `IQ1_S` | 256 | 50 | fallback | no |
| 20 | `IQ4_NL` | 32 | 18 | fallback | no |
| 21 | `IQ3_S` | 256 | 110 | fallback | no |
| 22 | `IQ2_S` | 256 | 82 | fallback | no |
| 23 | `IQ4_XS` | 256 | 136 | fallback | no |
| 24 | `I8` | 1 | 1 | non-float | no |
| 25 | `I16` | 1 | 2 | non-float | no |
| 26 | `I32` | 1 | 4 | non-float | `I32` |
| 27 | `I64` | 1 | 8 | non-float | `I64` |
| 28 | `F64` | 1 | 8 | unsupported | no |
| 29 | `IQ1_M` | 256 | 56 | fallback | no |
| 30 | `BF16` | 1 | 2 | float | `BF16` (bit patterns), `to_f32_vec` |
| 34 | `TQ1_0` | 256 | 54 | fallback | no |
| 35 | `TQ2_0` | 256 | 66 | fallback | no |
| 39 | `MXFP4` | 32 | 17 | fallback | no |
| 40 | `NVFP4` | 64 | 36 | fallback | no |
| 41 | `Q1_0` | 128 | 18 | unsupported | no |
| 42 | `Q2_0` | 64 | 18 | unsupported | no |
| 43 | `F8_E4M3` | 1 | 1 | unsupported | no |

- **float**: loaded like safetensors' `F32`/`F16`/`BF16`. **native**: kept quantized
  (quantization.md §1). **fallback**: dequantized when loading (quantization.md §1, owner decision D5:
  exactly the types gguf-py 0.19.0 dequantizes). **unsupported**: `UnsupportedWeightDtype` naming
  the tensor and its type (gguf-py 0.19.0 has no dequantizer for these: `Q8_1` and `Q8_K` are ggml's
  intermediate types for activations, `Q1_0`, `Q2_0` and `F8_E4M3` are newer than it, and `F64` is
  unsupported as in safetensors). **non-float**: `WeightDtype`.
- The ids 4, 5 (removed `Q4_2`, `Q4_3`), 31–33 (removed `Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`),
  36–38 (removed `IQ4_NL_4_4`, `IQ4_NL_4_8`, `IQ4_NL_8_8`) and every id ≥ 44 are **unknown**:
  rule 17. ggml gives the removed ids block size 0 and rejects them the same way.
- The block sizes and bytes come from ggml (`type_traits` and `sizeof(block_*)`, compiled at the
  pinned commit). They equal gguf-py 0.19.0's `GGML_QUANT_SIZES` except for **`Q8_1`**, where
  gguf-py 0.19.0 says 40 bytes and ggml 36 (`ggml_half2 ds` + 32 quants; gguf-py's master has
  fixed it). ggml is authoritative; no GGUF file stores `Q8_1` tensors in practice.
- Names are written as ggml's `GGMLQuantizationType` names (upper case) in Polypous's messages,
  `.polyp` files and fixtures. graph-ir.md §2.2 writes the native formats in lower case (`q4_k`)
  as storage dtypes; they are the same types.

### 2.3 Metadata

Each value has one of these types (`GGUFValueType`):

| Id | Type | Encoding | `MetadataValue` (§2.5) |
|---|---|---|---|
| 0 | `UINT8` | 1 byte | `U8(u8)` |
| 1 | `INT8` | 1 byte, two's complement | `I8(i8)` |
| 2 | `UINT16` | 2 bytes | `U16(u16)` |
| 3 | `INT16` | 2 bytes, two's complement | `I16(i16)` |
| 4 | `UINT32` | 4 bytes | `U32(u32)` |
| 5 | `INT32` | 4 bytes, two's complement | `I32(i32)` |
| 6 | `FLOAT32` | 4 bytes, IEEE binary32 | `F32(f32)` |
| 7 | `BOOL` | 1 byte, `0` or `1` (rule 10) | `Bool(bool)` |
| 8 | `STRING` | a string (§2.1): `u64` length, UTF-8 bytes (rules 8, 11) | `String(&str)` |
| 9 | `ARRAY` | element type (`u32`, any id here except 9), `u64` element count, then the elements, each encoded as its type (strings with their own lengths) | `Array(MetadataArray)` |
| 10 | `UINT64` | 8 bytes | `U64(u64)` |
| 11 | `INT64` | 8 bytes, two's complement | `I64(i64)` |
| 12 | `FLOAT64` | 8 bytes, IEEE binary64 | `F64(f64)` |

- **Nested arrays** (an array whose element type is `ARRAY`) are rejected (rule 7), as llama.cpp's
  reader does; no model file llama.cpp can load contains one.
- Floats are given as stored, NaN and infinities included; whether a non-finite value is acceptable
  is the consumer's decision (polyp-format.md §8.2 rejects it for hyperparameters).
- Keys are compared byte for byte. The reader gives every key and value, including keys it doesn't
  know; only `general.alignment` (rule 12) and `split.count` (rule 13) affect reading.

**Real files** (checked with a header reader written from this section): community `Q4_K_M`,
`Q5_K_M`, `Q8_0` and `IQ4_XS` files of Llama 3-8B-Instruct, Llama 3.2-1B-Instruct, gemma-2-2b-it,
Qwen2.5-0.5B-Instruct, Phi-3-mini-4k-instruct and Mistral-7B-Instruct-v0.3, and the 19 vocabulary
files `models/ggml-vocab-*.gguf` of llama.cpp: versions 3 (and 2 for `ggml-vocab-aquila.gguf`),
16–42 keys, alignment 32 everywhere (no `general.alignment` key), integer hyperparameters `UINT32`,
floats `FLOAT32`, `tokenizer.ggml.token_type` `ARRAY[INT32]`, `scores` `ARRAY[FLOAT32]`, up to
262,144 tokens and 514,906 merges (`ggml-vocab-gemma-4.gguf`), token texts up to 1,024 bytes and
merges up to 1,025, strings up to 12,045 bytes (a chat template), every one of their 5,246,317
strings (keys, values, array elements, tensor names) valid UTF-8, every `BOOL` `0` or `1`, tensor
names up to 33 bytes, at most 2 dims, and offsets exactly as rule 21 requires.

### 2.4 Validation (reader)

The reader rejects a file unless all of the following hold. It checks them in the order of the
file, before it exposes anything, and reports the first violation. The column "Reference" compares
with llama.cpp's `gguf.cpp` at the pinned commit (and its model loader for rule 22).

| # | Rule | `ErrorKind` | Reference |
|---|---|---|---|
| 1 | The file is at least 24 bytes long (magic, version, both counts) | `FileTooSmall` | same |
| 2 | The magic is `GGUF` | `InvalidMagic` | same |
| 3 | The version is 2 or 3. Version 0 is `UnsupportedVersion` (checked first, as llama.cpp does); a non-zero version whose low 16 bits are 0 (a version-3 big-endian file reads as `0x0300_0000`) is `BigEndian`; any other version (1, ≥ 4) is `UnsupportedVersion` | `UnsupportedVersion`, `BigEndian` | same tests, in the same order |
| 4 | `tensor_count ≤ 1,048,576` (`MAX_TENSORS`) and `metadata_kv_count ≤ 65,536` (`MAX_METADATA`). Each count is also checked against the bytes left after the 24 bytes of rule 1, separately and before anything is reserved: `tensor_count × 24` (a tensor info takes at least 24 bytes), then `metadata_kv_count × 14` (a key-value pair at least 14). The order is: `tensor_count`'s limit, `metadata_kv_count`'s limit, then `tensor_count × 24` against the bytes left, then `metadata_kv_count × 14` against the same bytes left (both limits before either bytes-left check, as the note on limits below requires) | `TooManyTensors`, `TooManyMetadata`; `UnexpectedEof` for a bytes-left check | **stricter**: llama.cpp allows up to `SIZE_MAX / sizeof(entry)` |
| 5 | Every field lies inside the file: no read starts or ends beyond its last byte | `UnexpectedEof` (naming what was being read: the key, or the tensor index and field) | same |
| 6 | A key is 1 to 65,535 bytes (`MAX_KEY_LEN`, checked from its length prefix before it is read), valid UTF-8, without a NUL byte, and no key appears twice | `InvalidKey`, `DuplicateKey` | empty, NUL and duplicates: same; length and UTF-8 **stricter** (the GGUF description requires both) |
| 7 | A value type is one of §2.3's ids; an array's element type is one of them except `ARRAY` | `InvalidValueType` (naming the key and the id), `NestedArray` | same |
| 8 | A string value or string array element is at most 67,108,864 bytes (`MAX_STRING_LEN`, 64 MiB: the size limit of a `tokenizer.json` in polyp-format.md §6.2, which some converters embed as a string) | `StringTooLong` | **stricter**: llama.cpp allows 1 GiB |
| 9 | An array has at most 16,777,216 elements (`MAX_ARRAY_LEN`), and `count × element size` (8 per string, its length prefix) fits in the bytes left in the file. Both are checked from the header before any element is read, the limit first | `ArrayTooLong`; `UnexpectedEof` for the bytes-left check | **stricter**: llama.cpp allows 2^30; the remaining-bytes check is the same |
| 10 | Every `BOOL` byte, scalar or array element, is `0` or `1` | `InvalidBool` | **stricter**: llama.cpp reads any non-zero byte as true; gguf-py writes `0`/`1` |
| 11 | Every string value and string array element is valid UTF-8 | `InvalidUtf8` (naming the key and the element index) | **stricter**: llama.cpp doesn't check |
| 12 | `general.alignment`, if present, is a `UINT32` power of two from 1 to 1,048,576 (2^20) | `InvalidAlignment` | type and power of two: same; the upper bound **stricter** |
| 13 | `split.count`, if present, is an integer (any integer type) at most 1 | `SplitFile` (naming the count) | Polypous only: llama.cpp loads split files through its loader (§2.7) |
| 14 | A tensor name is at most 63 bytes (ggml's `GGML_MAX_NAME − 1`, checked from its length prefix), valid UTF-8, without a NUL byte, and no name appears twice | `InvalidTensorName`, `DuplicateTensor` | length, NUL and duplicates: same; UTF-8 **stricter** |
| 15 | `n_dims ≤ 4` (`MAX_DIMS`, ggml's `GGML_MAX_DIMS`) | `RankTooLarge` | same |
| 16 | Every dim is at most `2^63 − 1`, `numel` is at most `2^63 − 1`, and every dim and `numel` fits in `usize` (checked multiplication) | `SizeOverflow` | same (`INT64_MAX`); the `usize` check matters on 32-bit targets |
| 17 | The type id is known (§2.2) | `UnknownGgmlType` (naming the id and the tensor) | same: llama.cpp rejects ids ≥ `GGML_TYPE_COUNT` and the removed ids (block size 0) |
| 18 | The row length `ne[0]` (1 for `n_dims = 0`) is a multiple of the type's block size `B` | `PartialBlock` (naming the type, the row length and `B`) | same |
| 19 | `nbytes = (numel / B) · S` fits in `usize`, and so do `offset + nbytes`, that sum rounded up to a multiple of `alignment` (rule 21), `data_offset` (`header_end` rounded up) and `data_offset + offset + nbytes` (checked arithmetic). An overflow of `data_offset` itself (possible only where `usize` has 32 bits) names the first tensor, the one whose data would start there | `SizeOverflow` (naming the tensor) | same |
| 20 | `offset` is a multiple of `alignment` | `MisalignedTensor` | same (implied by rule 21 there) |
| 21 | Tensor data is **packed in file order**: the first tensor's `offset` is 0, and each next tensor's `offset` is the previous tensor's `offset + nbytes` rounded up to a multiple of `alignment`. So tensors don't overlap, every gap is padding shorter than `alignment`, and a tensor's byte range is a function of the infos before it | `NonContiguous` (naming the tensor, its offset and the expected one) | same (`gguf_init_from_reader` requires `offset == ctx->size`) |
| 22 | Every tensor's data ends inside the file: `data_offset + offset + nbytes ≤ file length` | `DataOutOfBounds` | same as llama.cpp's model loader ("tensor data is not within the file bounds") |

Notes:

- **Limits before bytes left.** Every count and length read from the file (rule 4's counts, rule
  6's key length, rule 8's string length, rule 9's array count, rule 14's name length) is first
  checked against its limit and then against the bytes left in the file. A value that is both
  above its limit and beyond the end of the file is the limit's error (`TooManyTensors`,
  `TooManyMetadata`, `InvalidKey`, `StringTooLong`, `ArrayTooLong`, `InvalidTensorName`), not
  `UnexpectedEof`.
- **Trailing bytes** after the last tensor's data (its padding, or anything else) are allowed and
  ignored, as by llama.cpp; gguf-py's writer pads the last tensor too. With no tensors, bytes after
  the metadata are ignored likewise.
- **Zero-element tensors** (a dim of 0) are allowed: `nbytes = 0`, and the next tensor starts at the
  same offset.
- **Sizes before allocation.** Rules 4 and 9 bound what is reserved: memory while opening is
  proportional to the number of key-value pairs and tensors (each a small entry), not to the array
  lengths. Arrays are not copied: the reader walks their elements once to check rules 8–11 and keeps
  only their byte range; elements are decoded from the file bytes when they are accessed (§2.5). A
  `tokenizer.ggml.merges` array of 4,194,304 entries (the limit of pipelines.md §2.3.1) is well
  inside rules 8 and 9.
- **Untrusted input.** Every offset and size is computed with checked arithmetic, also when a `u64`
  is converted to a 32-bit `usize`; no value from the file is used as an allocation size before
  rules 4, 8 and 9 have bounded it; the reader never panics on malformed input.
- **What is not checked:** padding bytes, the values of metadata keys other than rules 12 and 13
  (in particular `general.architecture`, `general.file_type` and `general.quantization_version`),
  tensor names beyond rule 14, and the contents of tensor data (blocks with NaN scales are data).

### 2.5 API

Module `polypous_formats::gguf`. All fallible functions return `Result<T, Error>`. Borrowed values
(`&str`, `MetadataValue<'_>`, `&[u8]`) point into the file's bytes without copying.

```rust
// Opening
GgufFile::open(path) -> Result<GgufFile>                 // mmap; copy fallback, see §2.6
GgufFile::from_bytes(Vec<u8>) -> Result<GgufFile>        // owned buffer (tests, in-memory data)
file.path() -> Option<&Path>
file.is_memory_mapped() -> bool
file.version() -> u32                                    // 2 or 3
file.alignment() -> u64                                  // general.alignment or 32
file.data_offset() -> u64                                // absolute start of the data section (§2.1)

// Metadata (§2.3), in file order
file.metadata_len() -> usize
file.metadata() -> impl Iterator<Item = (&str, MetadataValue<'_>)>
file.get(key) -> Option<MetadataValue<'_>>               // None if absent

MetadataValue<'a>: U8(u8) | I8(i8) | U16(u16) | I16(i16) | U32(u32) | I32(i32) | U64(u64) | I64(i64)
                 | F32(f32) | F64(f64) | Bool(bool) | String(&'a str) | Array(MetadataArray<'a>)
  value.value_type() -> ValueType                       // the GGUF type (§2.3)
  value.as_int() -> Option<i128>                        // any integer type, exactly
  value.as_float() -> Option<f64>                       // FLOAT32 (widened exactly) or FLOAT64
  value.as_bool() -> Option<bool>, value.as_str() -> Option<&'a str>, value.as_array() -> Option<MetadataArray<'a>>
MetadataArray<'a>:
  array.element_type() -> ValueType                     // never Array
  array.len() -> usize, array.is_empty() -> bool        // from the header, before any element is read
  array.iter() -> impl Iterator<Item = MetadataValue<'a>>   // in order, no allocation per element
  array.get(i) -> Option<MetadataValue<'a>>             // O(1) for fixed-size types, O(i) for strings
ValueType: Uint8 | Int8 | Uint16 | Int16 | Uint32 | Int32 | Float32 | Bool | String | Array
         | Uint64 | Int64 | Float64;  id() -> u32, name() -> &'static str ("UINT32", …)

// Tensors (§2.1, §2.2), in file order
file.tensor_count() -> usize
file.tensors() -> impl Iterator<Item = &GgufTensorInfo>
file.contains(name) -> bool
file.info(name) -> Option<&GgufTensorInfo>
file.tensor(name) -> Result<GgufTensorView<'_>>         // TensorNotFound if absent

GgufTensorInfo: name() -> &str, ggml_type() -> GgmlType,
                ne() -> &[u64]                           // as stored, innermost first
                shape() -> &[usize]                      // graph order: reverse(ne)
                numel() -> usize, nbytes() -> usize
                offset() -> u64                          // relative to the data section
                byte_range() -> Range<u64>               // absolute: [data_offset + offset, … + nbytes)
GgufTensorView<'a>: info(), name(), ggml_type(), shape(), numel(),
                    data() -> &'a [u8]                   // the raw bytes (blocks for block types), no copy
                    values() -> Result<TensorValues>     // F32, F16, BF16, I32, I64 (§2.2)
                    to_f32_vec() -> Result<Vec<f32>>     // F32, F16, BF16
GgmlType (#[non_exhaustive]): F32 | F16 | Q4_0 | … | F8_E4M3   // every known id of §2.2
  GgmlType::from_id(u32) -> Option<GgmlType>             // None for unknown ids
  t.id() -> u32, t.name() -> &'static str ("Q4_K"), t.block_size() -> usize, t.block_bytes() -> usize
  t.row_bytes(row_len) -> Option<usize>                  // None unless row_len is a multiple of block_size (checked arithmetic)
```

- `TensorValues`, `f16_to_f32` and `bf16_to_f32` are §1.3's, shared by both readers (the reader
  task may move them to the crate root and keep them re-exported from `safetensors`); `values()` and
  `to_f32_vec()` decode as §1.1 does (copying,
  independent of alignment and host endianness). Other types return `UnsupportedDtype` naming the
  ggml type: decoding blocks is `polypous-quant`'s job (quantization.md §2), which gets the raw
  bytes from `data()` and the geometry from `GgmlType`.
- **Tokenizer and chat-template metadata are plain values:** `tokenizer.ggml.tokens` is an
  `ARRAY[STRING]`, `tokenizer.chat_template` a `STRING`; there is no tokenizer-specific API.
  `array.len()` gives `n_vocab` and the merge count before any element is read, so the consumer
  checks its own limits (pipelines.md §2.3.1) first.
- The resolved weight map (polyp-format.md §10.7) takes `shape()` and `byte_range()` of a tensor and
  narrows them for leading views; the runtime reads the bytes through `GgufFile`.

**Errors.** `Error` has the same form as §1.3's: an `ErrorKind` (`#[non_exhaustive]`: one variant
per rule of §2.4, plus `Io`, `FileTooLarge` (the copy fallback of a file whose length doesn't fit in
`usize`), `TensorNotFound`, `UnsupportedDtype` and `AllocationFailed`) and, where known, the file
path (`Error::path`), the metadata key (`Error::key`) and the tensor name (`Error::tensor`). Its
`Display` includes them. At the facade (the error table of public-api.md §1.3), `Io` maps to `Io`; `UnsupportedVersion`,
`BigEndian`, `UnknownGgmlType` and `SplitFile` (a file Polypous doesn't support, not a broken one)
map to `UnsupportedModel`; every other kind is `InvalidInput` with the file and tensor as context,
like a malformed safetensors file.

### 2.6 Memory mapping

As §1.4: `GgufFile::open` maps the file read-only with `memmap2` (the same single `unsafe`
function), under the same assumption that nobody modifies or truncates the file while it is mapped,
with the same Windows behavior and the same copy fallback (`is_memory_mapped()` tells which
happened). An empty file is not mapped; it fails rule 1.

Tensor data in the file is aligned to `alignment` relative to byte 0, and a mapping starts on a page
boundary, but the copy fallback and `from_bytes` give no alignment guarantee: views are `&[u8]`, and
consumers must not assume any alignment of `data()` (the CPU kernels read blocks byte by byte or
with unaligned loads, quantization.md §5).

### 2.7 What the reader does not interpret

- **Tokenizers and chat templates:** `polypous-pipelines` builds the tokenizer from the
  `tokenizer.ggml.*` values and renders `tokenizer.chat_template` (pipelines.md §2.3.1, §2.4).
- **Hyperparameters and weight names:** the `.polyp` layer reads `general.architecture` and the
  `<arch>.*` keys and maps tensor names to graph params (polyp-format.md §6.1, §8.2, §10), including
  the RoPE style of llama.cpp's permuted `q`/`k` rows.
- **Block contents:** dequantization and the quantized kernels are `polypous-quant`'s
  (quantization.md). The reader checks only the block geometry (rules 17–19).
- **Split files** (`gguf-split`'s `-00001-of-0000N.gguf`, marked by `split.count > 1`): rejected by
  rule 13 in v1, so a shard never loads as a partial model. Reading them is later work (they would
  need a multi-file view like §1.5's).
- **No GGUF writer** in M3. The GGUF test files are written by the generator with gguf-py
  (testing-strategy.md §3.12).
