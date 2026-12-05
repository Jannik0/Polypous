# Spec: Quantized Weights and Kernels

**Status:** Specified for M3 ([#136](https://github.com/Jannik0/Polypous/issues/136)): §1–§3 and §5
are binding for the quant fixtures (#137), `QTensor` and the CPU reference kernels (#142), SIMD and
threads (#143) and the CubeCL kernels (#144); §4 and §6 come from the T2 spec pass (PR 134).
**Crate:** `polypous-quant` · **Decisions:** [ADR-0005](../adr/0005-native-quantized-kernels.md),
[ADR-0015](../adr/0015-quantized-blocks-on-device.md) (device storage and kernel launch)

Quantized models must stay quantized in memory: a 7B Q4_K_M model should take ~4.5 GB, not ~14 GB.
Polypous therefore runs computations directly on GGUF block formats.

## 1. Scope

Every ggml type of [formats.md §2.2](formats.md#22-ggml-types) falls in one tier:

| Tier | Types | Treatment |
|---|---|---|
| **Native (v1)** | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` | Kept quantized; dedicated GPU and CPU kernels (§4, §5) |
| **Fallback** | Exactly the GGUF types gguf-py 0.19.0 dequantizes (owner decision D5): `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`, `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4` | Dequantized on the host to `f32` when loading (§2.6), then **rounded once to the compute dtype**, with a warning that names the tensor and the extra memory |
| **Float** | `F32`, `F16`, `BF16` | Standard tensors, cast once to the compute dtype ([runtime.md §2](runtime.md#2-weights)) |
| **Unsupported** | `Q8_1`, `Q8_K`, `Q1_0`, `Q2_0`, `F8_E4M3`, `F64` | `UnsupportedWeightDtype` naming the tensor and its type (no reference dequantizer in the pinned gguf-py) |
| Non-float | `I8`, `I16`, `I32`, `I64` | `WeightDtype` |
| *Native (later)* | `Q4_0`, `Q5_0`, `IQ4_XS`, `Q2_K`, `Q3_K`, … | Moved from the fallback tier when kernels exist, based on what users download |

`Q4_K_M` / `Q5_K_M` files mix `Q4_K`/`Q5_K` with `Q6_K` (and sometimes `Q8_0`) per tensor, so the
native set covers the most popular files completely: the Llama 3-8B-Instruct `Q4_K_M` file of the
exit check (owner decision D1) has 193 `Q4_K`, 33 `Q6_K` and 65 `F32` tensors (formats.md §2.3).

**Fallback target dtype** (open question of PR 134, decided here). A fallback tensor is dequantized
to `f32` (§2.6) and cast **once** to the compute dtype, without the `f16` step the earlier text had:
- **Precision:** with compute dtype `f32` the dequantized values arrive exactly; through `f16` they
  would be rounded to 11 bits, and values above 65,504 (a `Q8_0`-like block reaches 8.4e6) would
  become infinite. With compute dtype `bf16`, `f16` and then `bf16` would round twice. With compute
  dtype `f16` the result is the same either way (`f32 → f16` is one rounding), so `f16` is kept
  exactly when the compute dtype is `f16`.
- **Memory:** unchanged. The runtime casts every float param to the compute dtype anyway, so a
  fallback tensor takes `numel × sizeof(compute dtype)` on the device with or without an `f16` step;
  the `f16` step saved no device memory. On the host the dequantization is per row (§2.6), so the
  loader can work in row chunks; how the runtime stages the upload is runtime.md §2's.
- **Budget:** a fallback tensor costs about 3.5–7× its file size in `f16`/`f32` (against about
  4.5 bits per weight), so a model that is mostly in a fallback type doesn't fit the reference
  machine: the community `IQ4_XS` file of Mistral-7B-Instruct-v0.3 stores 193 of its 291 tensors
  as `IQ4_XS` (3.7 GB), which become 13.0 GiB in `f16`. Native kernels for popular types are the
  remedy (§7); the warning names the extra memory so that it is visible for mixed files.

## 2. Block layouts

All formats quantize along the **last dim** (the row; ggml's `ne[0]`): a tensor of shape
`[d0, …, dn]` has `rows = d0 · … · d(n−1)` rows (1 for rank 1) of `row_len = dn` elements, and
`row_len` must be a multiple of the block size `B`. Row `r` is `row_len / B` consecutive blocks
starting at byte `r · row_bytes`, with `row_bytes = (row_len / B) · S` (`S` the bytes per block);
block `k` of a row holds the row's elements `[k·B, (k + 1)·B)`. Layouts are byte-compatible with
ggml's `block_*` structs in `ggml/src/ggml-common.h` at commit `75bfc7d` (the reference commit of
formats.md §2), which are the authoritative source; the tables below restate them. Multi-byte
fields are little-endian. Block sizes and bytes per block of every GGUF type are in
[formats.md §2.2](formats.md#22-ggml-types).

### 2.1 The native formats

| Format | `B` | `S` | Bits/weight | Bytes | Field |
|---|---|---|---|---|---|
| `Q8_0` | 32 | 34 | 8.5 | 0–1 | `d`: f16 scale |
| | | | | 2–33 | `qs[32]`: `i8` quants |
| `Q4_K` | 256 | 144 | 4.5 | 0–1 | `d`: f16 super-block scale for the sub-block scales |
| | | | | 2–3 | `dmin`: f16 super-block scale for the sub-block mins |
| | | | | 4–15 | `scales[12]`: eight 6-bit scales and eight 6-bit mins, packed (§2.3) |
| | | | | 16–143 | `qs[128]`: 4-bit quants, two per byte |
| `Q5_K` | 256 | 176 | 5.5 | 0–1, 2–3, 4–15 | `d`, `dmin`, `scales[12]` as `Q4_K` |
| | | | | 16–47 | `qh[32]`: the fifth (high) bit of each quant |
| | | | | 48–175 | `qs[128]`: the low 4 bits, two per byte |
| `Q6_K` | 256 | 210 | 6.5625 | 0–127 | `ql[128]`: the low 4 bits, two per byte |
| | | | | 128–191 | `qh[64]`: the high 2 bits, four per byte |
| | | | | 192–207 | `scales[16]`: `i8` sub-block scales |
| | | | | 208–209 | `d`: f16 super-block scale |

`Q5_K`'s `qh` comes **before** `qs`, and `Q6_K`'s `d` is **last**.

### 2.2 Notation

The dequantization of every native format is defined below as a sequence of `f32` operations. It is
ggml's `dequantize_row_q8_0`, `dequantize_row_q4_K`, `dequantize_row_q5_K` and
`dequantize_row_q6_K` (`ggml/src/ggml-quants.c` at the reference commit), and gguf-py 0.19.0's
`dequantize_blocks` of the same types, which give identical bits (§2.5).

- `h(x)`: the f16 field `x` (bits `b0 | b1 << 8`) decoded **exactly** to `f32`. Every f16 value,
  subnormals, signed zeros and infinities included, is an `f32` value. A NaN decodes to a NaN; its
  payload and whether it is quieted are not specified (any NaN matches any NaN, §6).
- `f(n)`: an integer `n` converted to `f32`; exact, since every integer here is below `2^24` in
  magnitude.
- `a · b` and `a − b`: one `f32` multiplication or subtraction, rounded to nearest, ties to even.
  Parentheses give the order. Integer expressions (`&`, `|`, `>>`, `<<`, `+`, `−` on bytes) are exact
  and are evaluated before conversion.
- `y[j]`: element `j` of the block's output, `j` from 0 to `B − 1`.

### 2.3 Formulas

**`Q8_0`:** `y[j] = f(qs[j]) · h(d)` for `j` in `0…31`, with `qs[j]` read as `i8`.

**Sub-block scales and mins of `Q4_K` and `Q5_K`** (ggml's `get_scale_min_k4`): for sub-block
`j` in `0…7`, with `s = scales` read as bytes:

| `j` | 6-bit scale `sc(j)` | 6-bit min `m(j)` |
|---|---|---|
| `0…3` | `s[j] & 63` | `s[j + 4] & 63` |
| `4…7` | `(s[j + 4] & 15) \| ((s[j − 4] >> 6) << 4)` | `(s[j + 4] >> 4) \| ((s[j] >> 6) << 4)` |

So bytes 0–3 hold the low 6 bits of scales 0–3 and, in their top 2 bits, the top 2 bits of scales
4–7; bytes 4–7 the same for mins 0–3 and mins 4–7; bytes 8–11 the low 4 bits of scales 4–7 (low
nibble) and of mins 4–7 (high nibble).

**`Q4_K`:** sub-block `j` covers `y[32j … 32j + 31]`. For each pair `p` in `0…3` (sub-blocks
`a = 2p` and `b = 2p + 1`) and `l` in `0…31`:

```
d_a = h(d) · f(sc(a))        m_a = h(dmin) · f(m(a))
d_b = h(d) · f(sc(b))        m_b = h(dmin) · f(m(b))
y[64p + l]      = (d_a · f(qs[32p + l] & 15)) − m_a
y[64p + 32 + l] = (d_b · f(qs[32p + l] >> 4)) − m_b
```

**`Q5_K`:** as `Q4_K`, with 5-bit quants:

```
q_lo = (qs[32p + l] & 15) + 16 · ((qh[l] >> (2p)) & 1)
q_hi = (qs[32p + l] >> 4) + 16 · ((qh[l] >> (2p + 1)) & 1)
y[64p + l]      = (d_a · f(q_lo)) − m_a
y[64p + 32 + l] = (d_b · f(q_hi)) − m_b
```

(`qh[l]` holds the high bits of element `l` of all eight sub-blocks: bit `j` for sub-block `j`.)

**`Q6_K`:** the block is two halves `t` in `0…1` of 128 elements. With `L = ql[64t …]`,
`H = qh[32t …]`, `S = scales[8t …]` (read as `i8`) and, for `l` in `0…31`, `i = l / 16` (integer
division, 0 or 1):

```
q1 = ((L[l]      & 15) | (((H[l] >> 0) & 3) << 4)) − 32     y[128t + l]      = (h(d) · f(S[i]))     · f(q1)
q2 = ((L[l + 32] & 15) | (((H[l] >> 2) & 3) << 4)) − 32     y[128t + 32 + l] = (h(d) · f(S[i + 2])) · f(q2)
q3 = ((L[l]      >> 4) | (((H[l] >> 4) & 3) << 4)) − 32     y[128t + 64 + l] = (h(d) · f(S[i + 4])) · f(q3)
q4 = ((L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4)) − 32     y[128t + 96 + l] = (h(d) · f(S[i + 6])) · f(q4)
```

(`q1 … q4` are in `−32…31`; each of the 16 scales covers 16 consecutive elements.)

### 2.4 Why the order is binding, and why no device can change the result

**Every product is exact in `f32`.** An f16 value has an 11-bit significand; the integer factors
need at most 6 bits (`Q4_K`/`Q5_K` `sc`, `m`), 7 (`Q6_K` `|S| ≤ 128`), 5 (`|q| ≤ 32`), 4 or 5
(`Q4_K`/`Q5_K` quants) and 8 (`Q8_0` `|q| ≤ 128`). So `h(d) · f(sc)` has at most 17 significant
bits, `d_a · f(q)` 21 (`Q4_K`) or 22 (`Q5_K`), `(h(d) · f(S)) · f(q)` 23 (`Q6_K`) and
`f(q) · h(d)` 19 (`Q8_0`), all within `f32`'s 24 (ADR-0015, Consequences). No product overflows
(`|h(d) · S · q| ≤ 65,504 · 128 · 32 < 2^28`) or loses bits to underflow (the smallest non-zero
f16 magnitude is `2^-24`, far above `f32`'s normal range limit `2^-126`). Only the final
subtraction of `Q4_K` and `Q5_K` rounds, once. Hence:
- **FMA contraction can't change a value:** `fma(d_a, f(q), −m_a)` rounds the same exact product
  minus the same exact `m_a` once, so it equals `(d_a · f(q)) − m_a`. Every GPU of the reference
  machine contracts (M3-1, M3-2), lavapipe doesn't (M3-3), and both give the same bits.
- **The order still matters for signed zeros and special values,** which is why it is binding and
  not only "a correctly rounded result": in `Q6_K`, a zero scale with a negative quant gives
  `(h(d) · f(0)) · f(−5) = −0` for a positive `d`, but `h(d) · f(0 · −5) = +0`; with an infinite
  `d`, `inf · 0` is NaN in one order and may not be in another. Kernels compute exactly the
  expressions above: products from left to right, the integers converted separately, no folded
  constants (`d · (sc · q)`), no reordering, no `f16` arithmetic.
- **Special scales follow IEEE 754:** a NaN `d` or `dmin` gives NaN for every element it reaches; an
  infinite one gives ±inf, or NaN where it meets a zero factor or `inf − inf`. No kernel treats them
  specially.

### 2.5 Checked against the references

A throwaway script (not committed) compared, bit for bit with any NaN matching any NaN:
- gguf-py 0.19.0's `gguf.quants.dequantize` (NumPy 2.5.4, Python 3.13 and 3.14.6) with ggml's C `dequantize_row_*` at the
  reference commit, compiled twice (`-O2`, and `-O2 -march=native -ffp-contract=fast`, which
  contracts `d1 * q - m1` into FMAs), on 4,096 random blocks per type (random bytes, so about one f16
  scale in 32 is infinite or NaN), plus for the native types every pair of the f16 scales `±0`,
  `±2^-24`, the largest subnormal, the smallest normal, `±65504`, `±inf`, a quiet, a signaling and
  a negative NaN, and `1.0` in the `d`/`dmin` fields: **0 mismatches for all 23 types** gguf-py
  0.19.0 dequantizes (the native and the fallback types). NaN payloads differed for some `IQ*`
  types and, with contraction, for `Q4_K`/`Q5_K`; the values never did.
- §2.3's formulas, implemented element by element from this text in NumPy `float32` scalars, with
  gguf-py 0.19.0 on 1,024 blocks per format (the edge scales above, random bytes, and normal scales
  for half of the blocks): 0 mismatches for `Q8_0`, `Q4_K`, `Q5_K` and `Q6_K` (32,768 and 3 ×
  262,144 values, including 89–2,877 negative zeros, infinities and NaNs per format). As a
  negative control, `Q6_K` computed as `h(d) · f(S · q)` gave 645 mismatches (signed zeros and
  NaNs), and one flipped quant bit in `Q4_K`/`Q5_K` gave 837/838.

### 2.6 Fallback types

The dequantization of a fallback type (§1) is **defined as gguf-py 0.19.0's**
`gguf.quants.dequantize(blocks, type)`: the type's `dequantize_blocks` in `gguf/quants.py`, which
computes in NumPy `float32` (no contraction) and returns `f32`. The formulas are not restated here;
the bit-exact fixtures of every fallback type (testing-strategy.md §3.12) are the test.
- **Implementation:** host only (no GPU kernels), scalar Rust in `polypous-quant`. It may follow
  ggml's C `dequantize_row_<type>` at the reference commit instead of gguf-py's NumPy code: the two
  give identical bits on every fallback type (§2.5). Lookup tables (`kvalues_iq4nl`, the `iq*_grid`
  tables, `ksigns_iq2xs`, `kvalues_mxfp4`, …) are copied from `ggml-common.h` at the reference
  commit, with ggml's MIT notice in the source file.
- **Per row:** each block depends only on its own bytes, so a tensor can be dequantized in row
  chunks; the result is the same.
- **MXFP4 subnormals.** `MXFP4`'s E8M0 scale exponents 0 and 1 decode to `2^-128` and `2^-127`
  (ggml's `ggml_e8m0_to_fp32_half` special-cases them as `f32` subnormals; gguf-py gives the same
  bits), so some of their outputs are `f32` subnormals: 6 of the 14 non-zero 4-bit codes with
  exponent 0, 2 with exponent 1. No
  fixture contains them (`tools/ci/check_fixtures.py` rejects subnormal values in every fixture,
  and subnormals are backend-defined, graph-ir.md §3.1.8). They are covered by a Rust unit test in
  `polypous-quant` (#142) with hand-written exact expected values: the host dequantizer is plain
  Rust on the CPU, where `f32` subnormals are exact. Exponents from 2 up give only normal values.
- **Upgrading the pin** (a newer gguf-py) can add types to the fallback set (`Q1_0`, `Q2_0` and
  `F8_E4M3` have dequantizers on gguf-py's master); that is a spec change of §1 with new fixtures.

## 3. Representation

Per [ADR-0015](../adr/0015-quantized-blocks-on-device.md): the blocks are stored unchanged, on a
device as `i32` `DynTensor` words in row chunks, and on the host as bytes. `polypous-quant` holds no
Burn or CubeCL type in these structs and does no device bookkeeping of its own (transfers, memory
accounting and freeing are `DynTensor`'s).

```rust
/// A native quantized format (§1, §2.1).
#[non_exhaustive]
pub enum QuantFormat { Q8_0, Q4_K, Q5_K, Q6_K }
//  block_size() -> usize   32, 256, 256, 256
//  block_bytes() -> usize  34, 144, 176, 210
//  name() -> &'static str  "Q8_0", "Q4_K", "Q5_K", "Q6_K" (the GGUF names)

/// A quantized parameter: the weight of `nn.linear` or `nn.embedding` (§4).
pub struct QTensor {
    format: QuantFormat,
    shape: Vec<usize>,     // logical shape in graph order, e.g. [out_features, in_features]
    storage: QStorage,
}

pub enum QStorage {
    /// On a device (`cpu` included): the rows in chunks, in row order.
    Device(Vec<QChunk>),
    /// In host memory: all rows, contiguous (`rows · row_bytes` bytes).
    Host(HostBlocks),
}

pub struct QChunk {
    first_row: usize,      // the chunk holds rows [first_row, first_row + rows)
    rows: usize,
    words: DynTensor,      // dtype i32, shape [ceil(rows · row_bytes / 4)]
}

/// Block bytes in host memory: owned, or a shared read-only range of a buffer that outlives the
/// tensor (for example a memory-mapped file), without copying.
pub enum HostBlocks {
    Owned(Vec<u8>),
    Shared { buffer: Arc<dyn AsRef<[u8]> + Send + Sync>, range: Range<usize> },
}
```

The field names are illustrative; the invariants are binding.

**Shape invariants** (checked when a `QTensor` is built, before anything is allocated or uploaded;
error kinds below):
- rank ≥ 1 and every dim ≥ 1 (`InvalidShape`);
- `row_len` (the last dim) is a multiple of `block_size` (`InvalidShape`, naming the format and the
  row length; the runtime checks it first, runtime.md §2 step 3);
- `rows`, `row_bytes = (row_len / block_size) · block_bytes` and `rows · row_bytes` are computed
  with checked arithmetic (`SizeOverflow`), and the given bytes have exactly `rows · row_bytes`
  bytes (`LayoutMismatch`, naming the expected and the given length).

**Device storage** (`QStorage::Device`; built by uploading host blocks, runtime.md §2 step 5):
- **Words.** The bytes of a chunk, `b[0 … n)` with `n = rows · row_bytes`, are zero-padded to a
  multiple of 4 and packed little-endian: word `w` is `b[4w] | b[4w+1] << 8 | b[4w+2] << 16 |
  b[4w+3] << 24`, stored as the `i32` with that bit pattern. Kernels read byte `k` of the chunk as
  `(word[k >> 2] >> (8 · (k & 3))) & 0xff` (§5). Blocks are not aligned to words: a `Q8_0` block is
  34 bytes, and a row starts at byte `(r − first_row) · row_bytes` of its chunk.
- **Chunks.** With `L` the device's largest buffer in bytes: CubeCL's `max_page_size` rounded down to
  the device's memory alignment, `floor(max_page_size / alignment) · alignment` (the largest
  allocation CubeCL's pools accept), reported by the backend; `usize::MAX` for `cpu`, which has no
  buffer limit. An unaligned `max_page_size` itself is refused by CubeCL's dynamic pool, which
  rounds requests up to the alignment (M3-7; the Iris Xe reports 1,073,741,820 bytes). Every chunk's
  word buffer must be **strictly smaller than `L`** (ADR-0015 decision 4). The rows per chunk are
  `R = floor(4 · floor((L − 1) / 4) / row_bytes)`, the largest `R` with
  `4 · ceil(R · row_bytes / 4) < L`. If `R = 0` (one row doesn't fit) the tensor can't be stored:
  `RowTooLarge`, naming the row size and `L` (the runtime's `WeightTooLarge`). Otherwise the rows are
  split into `ceil(rows / R)` chunks of `R` rows, the last one holding the rest, in row order. On
  `cpu`, and whenever `rows ≤ R`, that is one chunk. The split depends only on the shape, the
  format and `L`, so it is reproducible.
- **Allocation.** Each chunk is one `DynTensor::from_data` upload; on GPU devices in CubeCL's
  persistent pool (ADR-0015 decision 5; the kernel-access helper of `polypous-backend` provides the
  upload). All sizes are checked before the first chunk is allocated; host staging buffers are
  reserved fallibly (`AllocationFailed`).
- **The CPU device.** On `cpu` the chunk is a `flex` tensor; the CPU kernels read its bytes in place
  through the helper's zero-copy view (ADR-0015 decision 2), which is valid only for the duration of
  the call. On the little-endian hosts Polypous supports (x86-64, AArch64), the in-memory bytes of
  the little-endian words are the block bytes in order. M3's runtime keeps every quantized weight as `QStorage::Device`, `cpu` included
  (runtime.md §2 step 5).

**Host storage** (`QStorage::Host`): the rows as one byte slice. Used for dequantize-on-load of
native-format params with another use (§4), as the input of uploads, by the CPU kernels' tests, and
later by the CPU and disk tiers of M4, which may point it straight into the memory-mapped file.
The CPU kernels take `&[u8]` of whole rows, so they run on host storage and on the `cpu` device's
view alike.

**Operations** (`polypous-quant`'s API; the runtime calls them, §4 gives the semantics):

```rust
QTensor::from_host(format, shape, HostBlocks) -> Result<QTensor>       // checks the invariants
qtensor.upload(&device) -> Result<QTensor>                             // QStorage::Device, chunked
qtensor.format(), qtensor.shape(), qtensor.rows(), qtensor.row_len(), qtensor.row_bytes()
qtensor.storage_bytes() -> usize                                       // rows · row_bytes
dequantize(&QTensor) -> Result<DynTensor>                              // f32, shape, on the storage's device
dequantize_host(BlockType, &[u8], shape) -> Result<Vec<f32>>           // host: native (§2.3) and fallback (§2.6) types
qmatvec(x: &DynTensor, w: &QTensor, bias: Option<&DynTensor>) -> Result<DynTensor>
qmatmul(x: &DynTensor, w: &QTensor, bias: Option<&DynTensor>) -> Result<DynTensor>
qget_rows(w: &QTensor, ids: &DynTensor, dtype: DType) -> Result<DynTensor>
```

- `BlockType` (`#[non_exhaustive]`) lists the native and the fallback types of §1, with the ggml
  type id, name, block size and bytes per block of formats.md §2.2 (`BlockType::from_ggml_id(u32)`;
  `None` for every other id); `QuantFormat` is its native subset. The runtime maps the reader's
  `GgmlType` to it by id, so `polypous-quant` doesn't depend on `polypous-formats`. A type without
  a `BlockType` is the runtime's `UnsupportedWeightDtype` (runtime.md §2 step 2).
  `dequantize_host` takes the tensor's shape in graph order, checks it like a `QTensor`'s, and
  allocates its output fallibly (`AllocationFailed`) after the size is checked.
- `qmatvec`/`qmatmul`: `x` has shape `[…, in]` with `in = row_len` and dtype `f32`, `f16` or
  `bf16` (the compute dtype), `w` shape `[out, in]`, `bias` shape `[out]` in `x`'s dtype; the result
  is `[…, out]` in `x`'s dtype. `qget_rows`: `ids` of dtype `i32`/`i64`, any shape `[…]`, result
  `[…, dim]` in the requested compute dtype (an argument of the call). Wrong shapes or dtypes are
  `ShapeMismatch`/`DtypeMismatch`, ids out of `[0, rows)` are `IndexOutOfRange` (checked before the
  kernel runs, graph-ir.md §3.1.8), all naming the values.
- Inputs and the weight must be on the same device (`DeviceMismatch`). Every output is an ordinary
  `DynTensor` on that device, built from the kernel's buffer by the helper. Its size is checked
  before it is allocated: an output that isn't strictly below the device's largest buffer is
  `OutputTooLarge` (for example `dequantize` of a large weight on lavapipe, M3-4).
- A weight in host storage (`QStorage::Host`) counts as on `cpu`: the inputs must be on `cpu`
  (`DeviceMismatch` otherwise), and the outputs are on `cpu` (owner decision, PR 164).

**Errors.** `polypous_quant::Error` carries a `#[non_exhaustive]` `QuantErrorKind`: `InvalidShape`,
`SizeOverflow`, `LayoutMismatch`, `RowTooLarge`, `OutputTooLarge`, `ShapeMismatch`, `DtypeMismatch`,
`DeviceMismatch`, `IndexOutOfRange`, `AllocationFailed` and `Backend` (an error
from a `DynTensor` operation or a kernel launch, with its source). The runtime maps them to its own
kinds (runtime.md §2 and §5: `WeightShape`, `WeightTooLarge`, `InvalidInput`, `OutOfMemory`,
`Backend`).

## 4. Operations on quantized tensors

| Op | Use | Kernel(s) |
|---|---|---|
| `dequantize` | Dequantize-on-load of a param with another use, fallback types (on the host, [runtime.md §2](runtime.md#2-weights)), debugging, transforms | GPU + CPU |
| `qmatvec` | `nn.linear` with few rows of activations (token-by-token decoding, batch ≤ 8) | GPU: per-row dot product with in-register dequantization · CPU: SIMD dot product |
| `qmatmul` | `nn.linear` with many rows (prompt prefill, ASR, diffusion) | GPU: dequantize tiles into shared memory, then tiled matmul · CPU: dequantize row panels + f32 GEMM |
| `qget_rows` | `nn.embedding` | Dequantize the selected rows only |

**Which ops take quantized params** ([graph-ir.md §2.2](graph-ir.md#22-dtypes), §3.3): only the
`weight` of `nn.linear` (`qmatvec`/`qmatmul`) and of `nn.embedding` (`qget_rows`). A param used by
both (tied embeddings) is one quantized tensor. A param with any other use, in any op or role, is
dequantized **once, when the model is loaded**, to the compute dtype, and every use sees that
tensor; the runtime logs a warning with the extra memory. Nothing is dequantized per call.

**Semantics.** Each kernel computes the op with the weight replaced by its exact `f32`
dequantization (§2; bit-exact, §6), so the result doesn't depend on the kernel chosen beyond §6's
tolerance:
- `qmatvec`/`qmatmul`: `y = x · dequant(W)ᵀ (+ bias)`, accumulated in `f32`, rounded once to the
  compute dtype `C`. `x` has dtype `C` (converted to `f32` inside). The runtime picks `qmatvec` when
  the activation row count (the product of all dims of `x` but the last) is at most 8, else
  `qmatmul`; the threshold is a performance choice and may change, the result may not.
- **Tile precision.** With compute dtype `f32`, `qmatmul` dequantizes tiles to `f32`. Only with an
  `f16` or `bf16` compute dtype may it stage tiles in `f16` (the "f16 paths" of §6): a `Q4_K` weight
  `(d·sc)·q − dmin·m` needs up to 21 significant bits and isn't exact in `f16`.
- `qget_rows`: `out = dequant(W)[ids]`, rounded once to `C` (exact for `f32`). Out-of-range ids are
  an error before the kernel runs (graph-ir.md §3.1.8).
- Kernels keep ggml's order of operations in the dequantization (§2.3, §2.4; ADR-0015,
  Consequences), so FMA contraction on GPUs can't change a dequantized value.

## 5. Kernel implementation

Every kernel computes §4's semantics with the weight dequantized exactly as §2.3 says. The
dequantized values are bit-exact on every device and every code path; only the accumulation of
`qmatvec`/`qmatmul` has a tolerance (§6).

### 5.1 GPU kernels (CubeCL)

- **One source.** Written once in **CubeCL**, compiled for CUDA, Vulkan (SPIR-V via wgpu) and Metal.
  No separate CUDA, GLSL or MSL kernels unless CubeCL can't express something, and then with an ADR.
- **Launch** (ADR-0015 decision 2): on the CubeCL client of the weight chunk being read, from the
  thread that runs the graph (so the kernel is ordered after the ops before it), one launch per
  chunk, each writing its rows of the output (`qmatvec`, `qmatmul`, `dequantize`) or the outputs of
  the ids in its rows (`qget_rows`). Outputs become `DynTensor`s through the helper.
- **Block reads** (ADR-0015 decision 3): the chunk is bound as `u32` words, bytes are extracted with
  shifts (§3), and f16 scales are **decoded from their bits** with integer operations into `f32`
  (exact, including subnormals; a NaN decodes to a NaN). Reading scales through an `f16` binding of
  the same buffer is an optional fast path where the device supports `f16`; it must give the same
  non-NaN values.
- **Dequantization in kernels** is §2.3's expressions in §2.3's order. Contraction into FMAs is
  allowed and happens (M3-1, M3-2): it can't change a value (§2.4). Kernels rely neither on fusion
  nor on separate rounding anywhere a value depends on it.
- **Accumulation** in `f32`, in any order (the tolerance of §6 allows for it); with compute dtype
  `f32`, tiles are dequantized to `f32`; `f16` staging only for `f16`/`bf16` compute (§4).
- **Bounds.** Every buffer index is in range by construction: shapes, ids and chunk sizes are
  checked before the launch (an out-of-range read is silent on some drivers, M1 findings in
  status.md §4). No kernel reads padding words as data.
- Workgroup sizes, tiling and vectorization are performance choices, free as long as the results
  hold.

### 5.2 CPU kernels

- **Scalar reference.** For each format, a scalar implementation that is the CPU reference and the
  fallback on every CPU: `dequantize` element by element exactly as §2.3; `qmatvec` computes each
  output element as `acc = 0.0f32; acc = acc + w_k · x_k` for `k` from 0 to `in − 1`, with `w_k`
  the dequantized weight and `x_k` the activation converted to `f32`, then adds the bias and rounds
  once to the compute dtype; `qmatmul` the same per output element; `qget_rows` dequantizes the
  selected rows.
- **SIMD** (owner decision D9): **AVX2 + FMA** on x86-64, selected at run time when
  `is_x86_feature_detected!` reports both `avx2` and `fma` (and `f16c`, if the kernel converts
  scales with it), detected once per process; otherwise the scalar kernels. NEON and AVX-512 are
  later (§7). The SIMD dequantization must give the scalar kernel's bits: FMA is allowed exactly
  where §2.4 shows the product is exact (`fmadd(d_a, q, −m_a)`), and f16 scales are decoded exactly
  (F16C's `vcvtph2ps` is exact). The accumulation order is free.
- **Testing every variant.** The kernel variant is an argument of the internal kernel functions:
  tests run the scalar and every variant the CPU supports on the same inputs against §6's
  references, and report a variant they couldn't run (for example AVX2 on a CPU without it) as
  skipped, never as passed. The runtime always uses the best detected variant.
- **`unsafe`.** Only in the SIMD module of `polypous-quant`, under a scoped
  `#[allow(unsafe_code)]`: functions with `#[target_feature(enable = "avx2,fma")]` are called only
  after the detection above, and every `unsafe` block has a SAFETY comment (the feature check, and
  the slice lengths checked before the loop). Loads and stores are unaligned (`_mm256_loadu_*`):
  block data has no alignment (formats.md §2.6, §3).
- **Threads** (`rayon`, owner decision D10): kernels run on the current `rayon` pool (the global
  one unless the caller installs another) and split the work over output rows: `qmatvec` over rows
  of `W`, `qmatmul` over row panels of `W` (and blocks of `x`'s rows). Each output element is
  computed by one task, in an order that doesn't depend on the number of threads or on scheduling,
  so results are **bit-identical across thread counts and runs** for one variant. Small calls stay
  on the calling thread (a minimum amount of work per task, a performance choice).
- **Memory.** No allocation proportional to the weight per call: `qmatmul` uses at most one
  dequantized `f32` row panel per thread as scratch, `qmatvec` none. The `f32` GEMM of `qmatmul`
  (dequantized panel × `x`) is Polypous's own code in `polypous-quant`; a GEMM crate would be a new
  dependency with its own reason and license check.
- **8-bit activations.** CPU kernels may quantize activations to 8 bits for integer dot products
  (ggml's `Q8_K` path) only later, behind a flag, after the float path is correct, and with its own
  tolerance; not in M3.
- **No panics.** Every length a kernel relies on comes from a `QTensor` whose invariants hold (§3)
  and from inputs checked at the op's entry.

## 6. Correctness

| Test | Reference | Tolerance |
|---|---|---|
| `dequantize` per format: native (every device) and fallback (host, §2.6) | gguf-py 0.19.0 (`gguf.quants.dequantize`) on fixture blocks, including edge cases (zero scales, extreme values, NaN and infinite scales; testing-strategy.md §3.12) | **bit-exact** in f32 on every device, any NaN matching any NaN |
| `qmatvec` / `qmatmul`, compute dtype `f32` | Dequantize → f64 matmul | `\|a − e\| ≤ 1e-3 · \|e\| + 1e-5 · Σ_j \|w_j · x_j\|` per output element |
| `qmatvec` / `qmatmul`, compute dtype `f16`/`bf16` (f16 paths) | Dequantize → f64 matmul on the `f16`/`bf16` activations | `\|a − e\| ≤ 1e-2 · \|e\| + 1e-3 · Σ_j \|w_j · x_j\|` |
| `qget_rows` | Dequantize → index | as `dequantize` for `f32` (bit-exact); `f16`/`bf16`: the dequantized value rounded once, exact |
| Scalar CPU vs SIMD CPU vs GPU | The f64 reference, each on its own | Same as above |
| End-to-end | llama.cpp logits for a fixed prompt | See [testing-strategy.md](../testing-strategy.md) |

**The `qmatvec`/`qmatmul` tolerance** (owner decision of 2026-12-01, PR 131). `w_j` is the
dequantized weight and `x_j` the activation of term `j` of the output's dot product; the sum
`Σ_j |w_j · x_j|` is computed by the generator in `f64`. A plain relative error is undefined near
zero: an output that cancels to almost nothing has a large relative error from `f32` accumulation
alone (spike, question 2: relative error 1.7e-2 on a 4096 × 4096 `Q8_0` matvec, while the error
divided by `Σ|w·x|` was 3.3e-7 on the CPU, lavapipe and every GPU of the reference machine). The
`atol` term scales with the size of the summed terms, so `1e-5` leaves a margin of about 30× for
`f32` accumulation in any order, FMA contraction included, and still catches a wrong formula
(errors of order `Σ|w·x|`).
- **f16 paths:** activations and outputs in `f16`/`bf16` (the output's rounding is covered by
  `rtol 1e-2`) and tiles possibly staged in `f16`, whose rounding adds at most `2^-11 ≈ 4.9e-4`
  times `Σ|w·x|`; `atol 1e-3` covers that worst case with a margin of 2×. Measured on
  `Q4_K`-shaped weights with `f16` tiles (NumPy, rows of 256 to 14,336): at most `7.6e-5 · Σ|w·x|`,
  0.045 of the tolerance.
- These tolerances are new rows, not changes of testing-strategy.md §2's matmul class, which keeps
  applying to `core.matmul` and `nn.linear` with float weights.

## 7. Later

- Native kernels for more types, by what users download: `Q4_0`, `Q5_0`, `IQ4_XS` (popular
  community files are mostly `IQ4_XS` and fall back today, §1), `Q2_K`, `Q3_K`.
- CPU SIMD for NEON and AVX-512 (owner decision D9); the 8-bit activation path (§5.2).
- Split GGUF files (formats.md §2.7) and a newer gguf-py pin with more fallback types (§2.6).
- Quantizing f16 safetensors models when loading (for example to `Q8_0`/`Q4_K`) so they fit on
  small machines ([project brief Q4](../project-brief.md#10-open-questions)) · KV-cache
  quantization · importance-matrix (`IQ*`) formats as native formats.
