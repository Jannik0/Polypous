# ADR-0015: Quantized blocks on the device as `i32` `DynTensor`s, kernels launched on their CubeCL client

- **Status:** Accepted (2026-12-01)
- **Date:** 2026-12-01
- **Updated:** 2026-12-05, factual correction: the cause of M3-7 (#144). The decision is unchanged.
- **Deciders:** project owner (+ authoring agent)
- **Supersedes / Superseded by:** — (the follow-up ADR that [ADR-0005](0005-native-quantized-kernels.md)'s
  consequences and [quantization.md §3](../specs/quantization.md#3-representation) ask for)

## Context

[ADR-0005](0005-native-quantized-kernels.md) keeps GGUF block formats quantized in memory and runs
Polypous's own CubeCL kernels on them. Tensors live in Burn's `Dispatch` backend
([ADR-0011](0011-use-burn-dispatch-for-backend-selection.md)) behind `DynTensor`, and Burn and
CubeCL types stay inside `polypous-backend` and `polypous-quant`
([ADR-0007](0007-burn-version-pinning.md)). quantization.md §3 leaves open how the raw block bytes
are stored on a device; the spike of #129 decided it by prototype. Sources: Burn 0.22.1, CubeCL
0.11.3, cubek 0.3.1, as pinned. Measured in a cloud session on the CPU (`flex`) and Vulkan on
lavapipe (Mesa, llvmpipe with LLVM 20.1.2), and on the reference machine (Windows 11, RTX 3060
Laptop 6 GB through CUDA and Vulkan, Iris Xe through Vulkan; summary below, full numbers in the
spike PR).

What Burn 0.22.1 offers:

- **A documented extension API.** `Tensor::try_into_primitive::<B>()` and
  `Tensor::from_primitive::<B>()` (`burn-tensor/src/tensor/api/extension.rs:95-122`) turn a tensor
  into its backend primitive and back. For every CubeCL runtime (CUDA, Vulkan, Metal) the backend is
  the one type `burn::backend::Cube`, and its primitive is `CubeTensor`, a struct with public fields
  `client` (the device's CubeCL `Client`), `handle` (the buffer), `meta`, `device`, `dtype`
  (`burn-cubecl/src/tensor/base.rs:20-33`) and a constructor `new_contiguous` (`:143-169`). On the
  CPU the primitive is `FlexTensor`, whose bytes are readable in place (`burn-flex/src/tensor.rs:122`,
  `layout.rs:139`). Polypous doesn't enable Burn's `fusion`; with it, the primitive would be a fusion
  handle instead.
- **One CubeCL client per device and process.** `cubecl::Device::client()`
  (`cubecl-0.11.3/src/device.rs:331`) returns the client Burn's tensors on that device use, with the
  same memory pools. Streams are per thread (`StreamId::current()`), so a kernel launched from the
  thread that issued the Burn ops is ordered after them without a sync.
- **Burn's quantized tensor type can't carry GGUF blocks unchanged.** `QuantScheme`
  (`cubecl-common/src/quant/scheme.rs:32-46, 527-535`) has symmetric and lookup-table modes only:
  no per-block minimum (`Q4_K`'s `dmin · m`), no two-level 6-bit packed sub-scales, and the scales
  are a separate binding from the values, so even `Q8_0`'s interleaved `d, qs[32]` blocks would have
  to be repacked.

**Reference machine results (Windows 11, 2026-12-01; NVIDIA 621.14, Intel 32.0.101.7092):**

- Options A and B work on `cuda:0` and both Vulkan GPUs, with outputs used as ordinary
  `DynTensor`s and block bytes unchanged after a round trip.
- `Q8_0` dequantization is **bit-exact on all three GPUs** (131,552 values with special scales,
  scales from their bits and through an f16 binding); the NVIDIA paths differ only in NaN payloads.
- **Every GPU contracts `a·b − c` into an FMA:** CUDA and both Vulkan drivers (NVIDIA and Intel).
  The `Q4_K` expression on real-format inputs still gives **0 mismatches** everywhere.
- Largest buffer accepted: `cuda:0` 1024 MiB (`max_page_size` 1536 MiB; 2047 MiB fails), Vulkan
  RTX 3060 4096 MiB (`max_page_size` 5994 MiB), Iris Xe 512 MiB: there **a buffer of 1024 MiB
  fails**. Failures are reported only at the next read, as on lavapipe.
- The cause of the Iris Xe failure (register M3-7, found in #144) is in CubeCL, not in the driver.
  The Iris Xe's `max_page_size` is 1,073,741,820 bytes (its `maxStorageBufferRange`, 4 bytes below
  1 GiB), which is not a multiple of the 64-byte memory alignment. CubeCL rounds each request up to
  the alignment, but its default (dynamic) pool rounds the page size down (to 1,073,741,760 bytes),
  so it refuses 1 GiB as too large, and would refuse a request of exactly `max_page_size` too.
  Requests 1 or 2 MiB smaller, two 512 MiB buffers at once and an exact-fit 1 GiB buffer in the
  persistent pool all work.
- Weights of Llama-3-8B `Q4_K_M` (4685.3 MiB): **4685.3 MiB reserved in CubeCL's persistent pool,
  against 4948.0 MiB in the default pool** (−263 MiB), on every GPU.

## Decision

1. **Device storage (option A).** A quantized tensor's block bytes are uploaded unchanged as an
   `i32` `DynTensor` of `ceil(bytes / 4)` words (zero-padded), through the normal
   `DynTensor::from_data`. `QStorage` on a device holds that `DynTensor` plus the format and the
   logical shape; it has no Burn or CubeCL type. Transfers (`to_device`), read-back (`to_data`),
   memory accounting and freeing are `DynTensor`'s.
2. **Kernel launch.** `polypous-backend` gives `polypous-quant` access, outside its documented
   public API (a `#[doc(hidden)]` module, as in the spike, or a sealed trait), to:
   - the CubeCL `Client` and buffer `Handle` of a contiguous `DynTensor` on a CubeCL device
     (`try_into_primitive::<Cube>()`; errors for `flex` and for tracked float tensors);
   - a `DynTensor` built from a `Handle` the kernel wrote (`CubeTensor::new_contiguous` +
     `from_primitive::<Cube>()`), so every kernel output is an ordinary `DynTensor` on the input's
     device;
   - a zero-copy `&[u8]` view of a contiguous `flex` tensor, for the CPU kernels.

   Only CubeCL types (`Client`, `Handle`, `cubecl::Device`) cross into `polypous-quant`, which
   ADR-0007 allows; no Burn type leaves `polypous-backend`. Kernels launch on the client of the
   tensor they read, from the thread that runs the graph.
3. **Kernels read blocks as `u32` words** and extract bytes with shifts. `Q8_0` blocks are 34 bytes
   (2-byte aligned) and 32-bit storage is the one type every device has. f16 scales are **decoded
   from their bits** with integer ops by default (exact, no `shaderFloat16` needed); reading them
   through an f16 binding of the same buffer is an optional fast path where the device supports
   f16.
4. **Large tensors are split into row chunks, each strictly below the device's largest buffer.**
   The largest buffer is CubeCL's `max_page_size` rounded down to the device's memory alignment,
   `floor(max_page_size / alignment) · alignment` (`max_page_size` is
   `min(maxStorageBufferRange, maxBufferSize)` on wgpu devices without 64-bit indexing). CubeCL
   rounds requests up to the alignment and its default pool refuses any request above the
   rounded-down page size, so an unaligned `max_page_size` is itself too large (M3-7: the Iris Xe).
   Checked before allocating: CubeCL reports a too-large allocation only at the next read.
5. **Weights are uploaded in CubeCL's persistent pool** (`Client::memory_persistent_allocation`),
   exact-fit: 4685.3 MiB reserved for Llama-3-8B `Q4_K_M`, against 4948.0 MiB in the default pool,
   on every GPU of the reference machine.

## Alternatives considered

- **(B) A raw CubeCL buffer** from the device's client (`client.create(bytes)`), held as a CubeCL
  `Handle` in `QStorage`. Works on the same client and pool (spike, question 1: the allocation
  shows in the same client's memory report). It reaches the same Burn internals for outputs (they
  must become `DynTensor`s either way), but `polypous-quant` then owns transfers, CPU fallbacks,
  read-back for debugging and memory accounting for quantized weights separately from every other
  tensor. On a CubeCL upgrade, `Handle`/`Client` changes hit `polypous-quant` directly (0.10 → 0.11
  made `Client` non-generic). Kept as the fallback if a Burn upgrade breaks option A's int-tensor
  path.
- **(C) Burn's own quantized tensor type:** can't carry GGUF blocks unchanged (see Context);
  rejected.
- **`u8` int tensors** instead of `i32`: Burn has no `u8` `DynTensor` dtype, and `u8` storage
  needs `storageBuffer8BitAccess`; the words are bytes either way.

**What breaks on a Burn/CubeCL upgrade, per option:**

| | A (this ADR) | B | C |
|---|---|---|---|
| Storage | Nothing: an `i32` `DynTensor` | `Handle`/`Client` API in `polypous-quant` | Burn's quantization scheme |
| Kernel inputs | The helper's `try_into_primitive::<Cube>()` and `CubeTensor`'s `client`/`handle`/`meta` fields (about 150 lines in `polypous-backend`) | `Handle`/`Client` | — |
| Kernel outputs | `CubeTensor::new_contiguous` + `from_primitive` (same helper) | the same | — |
| CPU path | `FlexTensor::bytes`/`layout` (same helper) | own host storage | — |
| Fusion turned on later | the helper must resolve fusion handles first | the same for outputs | — |

## Consequences

- `QTensor` keeps quantization.md §3's shape: `QStorage::Device(DynTensor)` (`i32` words, possibly
  several row chunks) or a host/memory-mapped byte slice. `polypous-quant` contains kernels and
  block logic, no device bookkeeping.
- The kernel-access helper in `polypous-backend` is new upgrade surface, small and in one file; the
  re-check after a Burn upgrade runs the quant kernel tests on every device.
- **Bit-exact dequantization stays the rule on GPUs** (testing-strategy.md §2): in ggml's formulas
  for `Q8_0`, `Q4_K`, `Q5_K` and `Q6_K` every product of an f16 scale and an integer quant or
  sub-scale is exact in f32 (an 11-bit f16 significand times integers of at most 7 + 5 bits:
  `Q6_K`'s `d · sc · q` needs 23 bits, `Q5_K`'s 22, `Q4_K`'s 21, `Q8_0`'s 18), so FMA contraction
  can't change a result, and no GPU tolerance is needed. Kernels must keep that order
  (`(d·sc)·q − dmin·m`, not `d·(sc·q)` with a rounded product, nor folded constants).
- **Contraction is confirmed on the GPUs:** CubeCL's CUDA path contracts every f32 `a·b ± c`
  (`cubecl-llvm/src/shared/to_llvm/math.rs:360-368`; M3-1), and CubeCL's SPIR-V has no
  `NoContraction`, so the NVIDIA and Intel Vulkan drivers contract too (M3-2). CubeCL's `fma()` is
  fused on the GPUs and unfused only on lavapipe (M3-3). Kernels may rely neither on separate
  rounding nor on fusion where it would matter.
- NaN scales give NaN, but NaN payloads differ by device (spike, question 2), so "bit-exact" in
  quantization.md §6 means bit-exact with any NaN matching any NaN, as the M1 op fixtures already
  compare.
- **On Windows (WDDM), an allocation that "fits" may not stay in VRAM:** on the 6 GB RTX 3060
  (which also drives the display), dedicated usage never exceeded about 5.9 GiB, and beyond that
  the driver moved allocations to system RAM without an error. M4's placement estimates must
  count with that limit, not with the reported memory.
- The `qmatvec`/`qmatmul` tolerance and composed attention are not part of this ADR; they are
  specified in the T2 spec pass (owner decisions 5 and 6 of 2026-12-01).
- Specs to update: quantization.md §3 (storage, chunking), §5 (word reads, f16 from
  bits), §6 (tolerance definition, NaN rule); architecture.md §2 (the kernel-access helper);
  status.md §4 (device buffer limits).
- The spike code (`spike` features of `polypous-backend` and `polypous-quant`) is removed or
  turned into the production helper when M3's kernels land.
