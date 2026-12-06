//! The `bf16` on Vulkan probe of issue #173: why `DynTensor::device_supports(vulkan:…, bf16)` is
//! false, and whether `bf16` **storage** with `f32` **compute** (option (b) of the issue) would work
//! on a Vulkan device.
//!
//! For every Vulkan device the tests may use it prints, on lines that start with
//! `BF16-VULKAN <device>`:
//!
//! - the device's name and driver (`describe_device`);
//! - CubeCL's `TypeUsage` set for `bf16` and, for comparison, `f16`, and what that set says about
//!   the `VK_KHR_shader_bfloat16` features CubeCL found and enabled: CubeCL 0.11.3 registers
//!   `bf16` `Conversion` exactly when the extension is present and `shaderBFloat16Type` is true,
//!   `Buffer` when, in addition, 16-bit storage-buffer access is, and `DotProduct` when
//!   `shaderBFloat16DotProduct` is (`cubecl-wgpu` `backend/vulkan.rs`, `register_types`); it
//!   enables on its device every feature it read (`backend/vulkan/features.rs`,
//!   `add_to_device_create`), so the set is also what the device was created with;
//! - Burn's `dtype_usage` and `supports_dtype` for the dtype, and our `device_supports` and the
//!   placement capability;
//! - where CubeCL registers `Buffer` and `Conversion` for the dtype (and only there, so nothing is
//!   launched on a device that can't compile it): a CubeCL kernel that widens every one of the
//!   65,536 bit patterns to `f32` and rounds `f32` values back (every finite pattern's value and
//!   the three values around the half-way point to the next pattern), compared with the host
//!   conversion (`half`, through Burn); then the same through Burn's own `cast` on a tensor
//!   built with Burn's `from_data`. Each step is guarded (a panic is caught and printed), and the
//!   probe goes on.
//!
//! Nothing here changes what the backend does: the probe reads properties, allocates its own
//! buffers and launches its own kernel. It stays as a re-check for a Burn or CubeCL upgrade.
//!
//! Software rasterizers (lavapipe) are used only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`, as in
//! the other GPU tests (lavapipe crashes on Debian 13, M0-9).
//!
//! ```text
//! cargo test -p polypous-backend --features vulkan --test bf16_vulkan_probe -- --include-ignored --nocapture
//! ```

#![cfg(feature = "vulkan")]
#![allow(clippy::unwrap_used, clippy::expect_used)]
// Test code: a panic is a test failure.
// CubeCL's `BufferArg::from_raw_parts` is `unsafe`; the one call (`buffer`) checks the length.
#![allow(unsafe_code)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use burn::backend::Backend as _;
use burn::tensor::{bf16, f16};
use cubecl::features::TypeUsage;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use polypous_backend::device::{BackendKind, DeviceId, describe_device, list_backend_devices};
use polypous_backend::kernel_access::cube_parts;
use polypous_backend::{DType, DynTensor, TensorData};

/// Widens every element of `input` to `f32` (`widened`) and rounds every element of `values` to
/// `F` (`narrowed`): the two conversions `bf16` storage with `f32` compute needs.
#[cube(launch)]
fn convert_probe<F: Float>(input: &[F], widened: &mut [f32], values: &[f32], narrowed: &mut [F]) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        widened[i] = f32::cast_from(input[i]);
    }
    if i < values.len() {
        narrowed[i] = F::cast_from(values[i]);
    }
}

/// One of the two 16-bit float types, with its host conversions.
#[derive(Clone, Copy)]
struct Half {
    name: &'static str,
    kind: FloatKind,
    burn: burn::tensor::DType,
    dtype: DType,
    /// The lowest `f32` mantissa bit below the type's precision: `x | half_ulp` is half-way to
    /// the next value of the type (for normal values).
    half_ulp: u32,
    to_f32: fn(u16) -> f32,
    from_f32: fn(f32) -> u16,
}

const BF16: Half = Half {
    name: "bf16",
    kind: FloatKind::BF16,
    burn: burn::tensor::DType::BF16,
    dtype: DType::BF16,
    half_ulp: 0x8000,
    to_f32: |bits| bf16::from_bits(bits).to_f32(),
    from_f32: |value| bf16::from_f32(value).to_bits(),
};

const F16: Half = Half {
    name: "f16",
    kind: FloatKind::F16,
    burn: burn::tensor::DType::F16,
    dtype: DType::F16,
    half_ulp: 0x1000,
    to_f32: |bits| f16::from_bits(bits).to_f32(),
    from_f32: |value| f16::from_f32(value).to_bits(),
};

/// Every Vulkan device the tests may use: software rasterizers only with
/// `POLYPOUS_TEST_SOFTWARE_VULKAN=1`.
fn vulkan_devices() -> Vec<DeviceId> {
    let listed = list_backend_devices(BackendKind::Vulkan).expect("Vulkan enumeration");
    let software = std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
    let usable: Vec<DeviceId> = listed
        .iter()
        .copied()
        .filter(|id| software || !id.is_software_rasterizer())
        .collect();
    if usable.is_empty() {
        eprintln!(
            "BF16-VULKAN SKIP: no Vulkan device to probe (listed: {listed:?}; set \
             POLYPOUS_TEST_SOFTWARE_VULKAN=1 for lavapipe)"
        );
    }
    usable
}

/// The text of a caught panic.
fn panic_text(panic: Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "a panic without a message".to_string())
        .lines()
        .next()
        .unwrap_or_default()
        .to_string()
}

/// Runs `step`, turning an error or a panic into the printed text.
fn guarded(step: impl FnOnce() -> Result<String, String>) -> String {
    match catch_unwind(AssertUnwindSafe(step)) {
        Ok(Ok(text)) => text,
        Ok(Err(err)) => format!("FAILED error=\"{err}\""),
        Err(panic) => format!("FAILED panicked=\"{}\"", panic_text(panic)),
    }
}

/// A buffer argument of `len` elements of `width` bytes on `handle`, after checking that the
/// handle holds them.
fn buffer(handle: &Handle, len: usize, width: usize) -> Result<BufferArg, String> {
    let bytes = len.checked_mul(width).ok_or("buffer size overflows")?;
    let have = handle.size_in_used();
    if len == 0 || u64::try_from(bytes).map_or(true, |bytes| bytes > have) {
        return Err(format!(
            "a binding of {len} elements of {width} bytes on a buffer of {have} bytes"
        ));
    }
    // SAFETY: the binding covers `len · width` bytes, which the check above shows lie within the
    // buffer; the kernel indexes each binding only below its length.
    Ok(unsafe { BufferArg::from_raw_parts(handle.clone(), len) })
}

/// Every 16-bit pattern, in order.
fn all_patterns() -> Vec<u16> {
    (0..=u16::MAX).collect()
}

/// The `f32` values to round: for every pattern whose value is finite, the value itself and
/// the three values just below, at and just above the half-way point to the next pattern.
fn narrowing_inputs(half: Half) -> Vec<f32> {
    let mut values = Vec::with_capacity(4 * 65_536);
    for bits in all_patterns() {
        let value = (half.to_f32)(bits);
        if !value.is_finite() {
            continue;
        }
        let base = value.to_bits();
        values.push(value);
        for offset in [half.half_ulp - 1, half.half_ulp, half.half_ulp + 1] {
            let candidate = f32::from_bits(base | offset);
            // Always finite (the pattern's value is), but kept as a guard. For `f16` subnormals the
            // offsets are not half-way points; the host comparison holds for any value.
            if candidate.is_finite() {
                values.push(candidate);
            }
        }
    }
    values
}

/// Little-endian `f32` words from bytes.
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect()
}

/// Little-endian `u16` words from bytes.
fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect()
}

/// Compares widened values with the host's: equal bits, or both NaN (a NaN's payload and
/// quiet bit may change in a conversion; counted separately).
fn compare_widened(half: Half, got: &[f32]) -> String {
    let mut mismatches = 0usize;
    let mut nan_bits_differ = 0usize;
    let mut first = Vec::new();
    for (bits, &value) in all_patterns().into_iter().zip(got) {
        let want = (half.to_f32)(bits);
        if want.to_bits() == value.to_bits() {
            continue;
        }
        if want.is_nan() && value.is_nan() {
            nan_bits_differ += 1;
            continue;
        }
        mismatches += 1;
        if first.len() < 3 {
            first.push(format!(
                "{bits:#06x}->{:#010x}(host {:#010x})",
                value.to_bits(),
                want.to_bits()
            ));
        }
    }
    format!(
        "widen_patterns={} widen_mismatches={mismatches} widen_nan_bits_differ={nan_bits_differ}{}",
        got.len(),
        if first.is_empty() {
            String::new()
        } else {
            format!(" widen_first=[{}]", first.join(","))
        }
    )
}

/// Compares rounded values with the host's (round to nearest, ties to even), and says whether
/// every mismatch is truncation (round toward zero), which Vulkan also allows for a conversion
/// without a rounding-mode decoration.
fn compare_narrowed(half: Half, values: &[f32], got: &[u16]) -> String {
    let mut mismatches = 0usize;
    let mut truncated = 0usize;
    let mut first = Vec::new();
    for (&value, &bits) in values.iter().zip(got) {
        let want = (half.from_f32)(value);
        if want == bits {
            continue;
        }
        mismatches += 1;
        let toward_zero = (half.from_f32)(f32::from_bits(
            value.to_bits() & !(half.half_ulp | (half.half_ulp - 1)),
        ));
        if bits == toward_zero {
            truncated += 1;
        }
        if first.len() < 3 {
            first.push(format!(
                "{:#010x}->{bits:#06x}(host {want:#06x})",
                value.to_bits()
            ));
        }
    }
    format!(
        "narrow_values={} narrow_mismatches={mismatches} narrow_mismatches_truncated={truncated}{}",
        got.len(),
        if first.is_empty() {
            String::new()
        } else {
            format!(" narrow_first=[{}]", first.join(","))
        }
    )
}

/// Option (b)'s two conversions in a CubeCL kernel of our own, compared with the host.
fn kernel_round_trip(client: &cubecl::client::Client, half: Half) -> Result<String, String> {
    let patterns = all_patterns();
    let values = narrowing_inputs(half);
    let input_bytes: Vec<u8> = patterns.iter().flat_map(|b| b.to_le_bytes()).collect();
    let value_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let input = client.create_from_slice(&input_bytes);
    let values_handle = client.create_from_slice(&value_bytes);
    let widened = client.empty(patterns.len() * 4);
    let narrowed = client.empty(values.len() * 2);

    let units = patterns.len().max(values.len());
    let dim = CubeDim::new_1d(256);
    let count = cubecl::calculate_cube_count_elemwise(client, units, dim);
    let input_arg = buffer(&input, patterns.len(), 2)?;
    let widened_arg = buffer(&widened, patterns.len(), 4)?;
    let values_arg = buffer(&values_handle, values.len(), 4)?;
    let narrowed_arg = buffer(&narrowed, values.len(), 2)?;
    match half.kind {
        FloatKind::BF16 => convert_probe::launch::<bf16>(
            client,
            count,
            dim,
            input_arg,
            widened_arg,
            values_arg,
            narrowed_arg,
        ),
        _ => convert_probe::launch::<f16>(
            client,
            count,
            dim,
            input_arg,
            widened_arg,
            values_arg,
            narrowed_arg,
        ),
    }

    let widened = client
        .read_one(widened)
        .map_err(|err| format!("reading the widened values: {err}"))?;
    let narrowed = client
        .read_one(narrowed)
        .map_err(|err| format!("reading the rounded values: {err}"))?;
    let widened = f32s(&widened);
    let narrowed = u16s(&narrowed);
    if widened.len() < patterns.len() || narrowed.len() < values.len() {
        return Err(format!(
            "short read: {} widened, {} rounded",
            widened.len(),
            narrowed.len()
        ));
    }
    Ok(format!(
        "{} {}",
        compare_widened(half, &widened[..patterns.len()]),
        compare_narrowed(half, &values, &narrowed[..values.len()])
    ))
}

/// The same two conversions through Burn: a `bf16` tensor from `from_data`, `cast` to `f32`,
/// and an `f32` tensor `cast` to `bf16`. This is what a `bf16`-storage op on Vulkan would build
/// on if it used Burn's tensors and casts as they are.
fn burn_round_trip(device: &burn::tensor::Device, half: Half) -> Result<String, String> {
    use burn::tensor::{Tensor, TensorData as BurnData};
    let patterns = all_patterns();
    let values = narrowing_inputs(half);
    let input_bytes: Vec<u8> = patterns.iter().flat_map(|b| b.to_le_bytes()).collect();
    let input = BurnData::from_bytes_vec(input_bytes, [patterns.len()], half.burn);
    let widened = Tensor::<1>::from_data(input, device)
        .cast(burn::tensor::DType::F32)
        .into_data();
    let widened = f32s(widened.as_bytes());

    let value_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let input = BurnData::from_bytes_vec(value_bytes, [values.len()], burn::tensor::DType::F32);
    let narrowed = Tensor::<1>::from_data(input, device)
        .cast(half.burn)
        .into_data();
    let narrowed = u16s(narrowed.as_bytes());
    if widened.len() < patterns.len() || narrowed.len() < values.len() {
        return Err(format!(
            "short read: {} widened, {} rounded",
            widened.len(),
            narrowed.len()
        ));
    }
    Ok(format!(
        "{} {}",
        compare_widened(half, &widened[..patterns.len()]),
        compare_narrowed(half, &values, &narrowed[..values.len()])
    ))
}

/// The usage flags of a CubeCL `TypeUsage` set, in a fixed order.
fn usage_text(usage: cubecl::ir::EnumSet<TypeUsage>) -> String {
    let names: Vec<&str> = [
        (TypeUsage::Conversion, "Conversion"),
        (TypeUsage::Arithmetic, "Arithmetic"),
        (TypeUsage::DotProduct, "DotProduct"),
        (TypeUsage::Buffer, "Buffer"),
    ]
    .into_iter()
    .filter(|(flag, _)| usage.contains(*flag))
    .map(|(_, name)| name)
    .collect();
    format!("{{{}}}", names.join(","))
}

fn probe_device(id: DeviceId) {
    let tag = format!("BF16-VULKAN {id}");
    let info = describe_device(id);
    println!(
        "{tag} name=\"{}\" driver=\"{}\" status={:?}",
        info.name,
        info.driver.as_deref().unwrap_or("?"),
        info.status
    );
    println!(
        "{tag} placement_capabilities f16={} bf16={}",
        info.capabilities.f16, info.capabilities.bf16
    );

    // The CubeCL client and device Burn uses for `id`, through a one-element `f32` tensor.
    let parts = catch_unwind(AssertUnwindSafe(|| {
        let one = TensorData::new(DType::F32, vec![1], 1f32.to_le_bytes().to_vec())
            .map_err(|err| err.to_string())?;
        let tensor = DynTensor::from_data(&one, id).map_err(|err| err.to_string())?;
        cube_parts(&tensor).map_err(|err| err.to_string())
    }));
    let parts = match parts {
        Ok(Ok(parts)) => parts,
        Ok(Err(err)) => {
            println!("{tag} FAILED opening the device: {err}");
            return;
        }
        Err(panic) => {
            println!(
                "{tag} FAILED opening the device: panicked=\"{}\"",
                panic_text(panic)
            );
            return;
        }
    };
    let client = parts.client.clone();
    let burn_device = burn::tensor::Device::new(parts.device.clone());
    let properties = client.properties();
    // CubeCL registers `Buffer` for `i16`, `u16` and `f16` only with 16-bit storage-buffer
    // access (and their own feature), so `true` proves 16-bit storage; `false` doesn't disprove it.
    let storage16 = [
        ElemType::Int(cubecl::ir::IntKind::I16),
        ElemType::UInt(cubecl::ir::UIntKind::U16),
        ElemType::Float(FloatKind::F16),
    ]
    .into_iter()
    .any(|ty| properties.type_usage(ty).contains(TypeUsage::Buffer));

    for half in [F16, BF16] {
        let usage = properties.type_usage(ElemType::Float(half.kind));
        let name = half.name;
        println!("{tag} {name} cubecl_type_usage={}", usage_text(usage));
        if half.kind == FloatKind::BF16 {
            // What the set says about the extension (see the module docs for the rules).
            println!(
                "{tag} bf16 derived ext_and_shaderBFloat16Type={} shaderBFloat16DotProduct={} \
                 storage16_shown_by_other_types={storage16}",
                usage.contains(TypeUsage::Conversion),
                usage.contains(TypeUsage::DotProduct),
            );
        }
        let dtype_usage =
            burn::backend::Dispatch::dtype_usage(burn_device.as_dispatch(), half.burn);
        let supports = burn_device.supports_dtype(half.burn);
        let ours = DynTensor::device_supports(id, half.dtype)
            .map_or_else(|err| format!("error \"{err}\""), |ok| ok.to_string());
        println!(
            "{tag} {name} burn_dtype_usage={dtype_usage:?} burn_supports_dtype={supports} \
             polypous_device_supports={ours}"
        );

        if !usage.is_superset(TypeUsage::Buffer | TypeUsage::Conversion) {
            println!(
                "{tag} {name} round_trip SKIPPED: the device has no {name} buffers and \
                 conversions (nothing launched)"
            );
            continue;
        }
        let kernel = guarded(|| kernel_round_trip(&client, half));
        println!("{tag} {name} kernel_round_trip {kernel}");
        let burn = guarded(|| burn_round_trip(&burn_device, half));
        println!("{tag} {name} burn_cast_round_trip {burn}");
    }
}

/// The probe: one block of `BF16-VULKAN` lines per Vulkan device. It fails only if Vulkan
/// enumeration does; every finding is printed, not asserted, for the owner's report (#173).
#[test]
#[ignore = "gpu"]
fn bf16_vulkan_probe() {
    for id in vulkan_devices() {
        probe_device(id);
    }
}
