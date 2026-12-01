# Spec: Quantized Weights and Kernels

**Status:** Draft. Implemented in M3. **Crate:** `polypous-quant` · **Decision:** [ADR-0005](../adr/0005-native-quantized-kernels.md)

Quantized models must stay quantized in memory: a 7B Q4_K_M model should take ~4.5 GB, not ~14 GB.
Polypous therefore runs computations directly on GGUF block formats.

## 1. Scope

| Tier | Formats | Treatment |
|---|---|---|
| **Native (v1)** | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` | Kept quantized; dedicated GPU + CPU kernels |
| **Native (later)** | `Q4_0`, `Q5_0`, `Q2_K`, `Q3_K`, `IQ4_XS`, … | Added based on what users download |
| **Fallback** | Every other GGUF type | Dequantized to `f16` when loading, with a warning that includes the extra memory |
| **Float** | `F32`, `F16`, `BF16` | Standard Burn tensors |

`Q4_K_M` / `Q5_K_M` files mix `Q4_K`/`Q5_K` with `Q6_K` (and sometimes `Q8_0`) per tensor, so the v1
set covers the most popular files completely.

## 2. Block layouts (reference)

All formats quantize along the **last (row) dimension**. Row length must be a multiple of the block
size. Layouts are byte-compatible with ggml, and ggml's `block_*` struct definitions are the
authoritative source.

| Format | Elements/block | Bytes/block | Bits/weight | Layout |
|---|---|---|---|---|
| `Q8_0` | 32 | 34 | 8.5 | f16 scale `d`; 32 × i8 |
| `Q4_K` | 256 | 144 | 4.5 | f16 `d`, f16 `dmin`; 12 B packed 6-bit scales/mins for 8 sub-blocks; 128 B 4-bit quants |
| `Q5_K` | 256 | 176 | 5.5 | as Q4_K + 32 B high bits |
| `Q6_K` | 256 | 210 | 6.5625 | 128 B low 4 bits; 64 B high 2 bits; 16 × i8 sub-block scales; f16 `d` |

## 3. Representation

```rust
pub struct QTensor {
    format: QuantFormat,     // Q8_0, Q4_K, ...
    shape: Vec<usize>,       // logical shape, e.g. [out_features, in_features]
    data: QStorage,          // raw block bytes, on a device or memory-mapped
}
```

- Device-resident storage is a raw byte buffer. Whether it uses a Burn tensor type (for example a
  `u8`/`u32` int tensor, or Burn's own quantized tensor type if it can carry GGUF blocks) or a CubeCL
  buffer handle directly is decided by a **spike at the start of M3**, recorded as an ADR.
- CPU-tier and Disk-tier storage may point straight into the memory-mapped file (zero copy).
- `QTensor` is a parameter type only. Activations are always `f32`/`f16`.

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
- Kernels keep ggml's order of operations in the dequantization (ADR-0015, Consequences), so FMA
  contraction on GPUs can't change a dequantized value.

## 5. Kernel implementation

- **GPU:** written once in **CubeCL**, compiled for CUDA, Vulkan (SPIR-V via wgpu) and Metal.
  Do not write separate CUDA/GLSL/MSL kernels unless CubeCL cannot express something, and record that in an ADR.
- **CPU:** Rust with runtime SIMD dispatch (`AVX2`/`FMA`, `AVX-512` where available, `NEON` on ARM)
  and a scalar fallback that is the CPU reference. Parallelized over output rows with `rayon`.
- **Accumulation** is in f32. CPU kernels may quantize activations to 8 bits for faster integer dot
  products (like ggml's `Q8_K` path) only behind a flag, after the float path is correct.

## 6. Correctness

| Test | Reference | Tolerance |
|---|---|---|
| `dequantize` per format | `gguf-py` (`gguf.quants.dequantize`) on fixture blocks, including edge cases (zero scales, extreme values, NaN and infinite scales) | **bit-exact** in f32 on every device, any NaN matching any NaN |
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

Quantizing f16 safetensors models when loading (for example to Q8_0/Q4_K) so they fit on small
machines ([project brief Q4](../project-brief.md#10-open-questions)) · KV-cache quantization ·
importance-matrix (`IQ*`) formats.
