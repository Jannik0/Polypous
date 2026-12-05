//! Tests of the kernel-access helper (ADR-0015 decision 2). The CPU tests run everywhere; the
//! CubeCL tests are `#[ignore = "gpu"]` and run on every GPU device of the compiled-in backends
//! (software rasterizers only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`).

use super::*;
use crate::tensor::TensorData;

fn word_bytes(count: usize) -> Vec<u8> {
    (0..count * 4)
        .map(|i| (i.wrapping_mul(37) ^ 0xa5) as u8)
        .collect()
}

#[test]
fn flex_bytes_are_the_uploaded_words_in_place() {
    let bytes = word_bytes(9);
    let tensor = upload_words(bytes.clone(), DeviceId::Cpu).unwrap();
    assert_eq!(tensor.dtype(), DType::I32);
    assert_eq!(tensor.shape(), vec![9]);
    let (seen, first, second) =
        with_flex_bytes(&tensor, |view| (view.to_vec(), view.as_ptr(), view.len())).unwrap();
    assert_eq!(seen, bytes);
    // Zero-copy: a second view sees the same memory.
    let again = with_flex_bytes(&tensor, |view| (view.as_ptr(), view.len())).unwrap();
    assert_eq!((first, second), again);
    // And the words read back through the normal path are the same bytes.
    assert_eq!(tensor.to_data().unwrap().bytes, bytes);
}

#[test]
fn flex_bytes_of_from_data_tensors() {
    let data = TensorData::new(DType::F32, vec![2, 2], word_bytes(4)).unwrap();
    let tensor = DynTensor::from_data(&data, DeviceId::Cpu).unwrap();
    let view = with_flex_bytes(&tensor, <[u8]>::to_vec).unwrap();
    assert_eq!(view, data.bytes);
}

#[test]
fn flex_bytes_refuse_tracked_tensors() {
    let data = TensorData::new(DType::F32, vec![4], word_bytes(4)).unwrap();
    let tracked = DynTensor::from_data(&data, DeviceId::Cpu)
        .unwrap()
        .require_grad()
        .unwrap();
    assert!(matches!(
        with_flex_bytes(&tracked, |_| ()),
        Err(TensorError::Backend { .. })
    ));
}

#[test]
fn flex_bytes_refuse_non_contiguous_tensors() {
    let data = TensorData::new(DType::I32, vec![2, 3], word_bytes(6)).unwrap();
    let tensor = DynTensor::from_data(&data, DeviceId::Cpu).unwrap();
    let transposed = tensor.transpose(0, 1).unwrap();
    assert!(matches!(
        with_flex_bytes(&transposed, |_| ()),
        Err(TensorError::Backend { .. })
    ));
}

#[test]
fn upload_words_checks_the_length() {
    for len in [0, 1, 3, 5] {
        assert!(matches!(
            upload_words(vec![0; len], DeviceId::Cpu),
            Err(TensorError::InvalidData { .. })
        ));
    }
}

#[test]
fn cpu_has_no_buffer_limit() {
    assert_eq!(max_buffer_bytes(DeviceId::Cpu).unwrap(), usize::MAX);
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn gpu_devices() -> Vec<DeviceId> {
    let options = crate::device::EnumerateOptions {
        software_rasterizers: std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN")
            .is_ok_and(|v| v == "1"),
    };
    let listed: Vec<DeviceId> = crate::device::list_devices()
        .into_iter()
        .filter(|&id| id != DeviceId::Cpu)
        .collect();
    assert!(!listed.is_empty(), "no GPU device found");
    let (skipped, devices): (Vec<_>, Vec<_>) =
        listed.into_iter().partition(|&id| options.skips(id));
    for id in skipped {
        eprintln!("skipped {id}: software rasterizer (POLYPOUS_TEST_SOFTWARE_VULKAN=1 tests it)");
    }
    devices
}

/// `upload_words` (persistent pool), `cube_parts` and `from_cube_handle` on every GPU: the words
/// survive the round trip, the parts describe a contiguous buffer, and a tensor rebuilt from the
/// handle reads back the same bytes.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn cube_round_trip() {
    for device in gpu_devices() {
        let limit = max_buffer_bytes(device).unwrap();
        assert!(limit > 4096, "{device}: largest buffer {limit}");
        let bytes = word_bytes(33);
        let tensor = upload_words(bytes.clone(), device).unwrap();
        assert_eq!(tensor.device(), device);
        assert_eq!(tensor.to_data().unwrap().bytes, bytes, "{device}");

        let parts = cube_parts(&tensor).unwrap();
        assert_eq!(parts.shape, vec![33]);
        assert!(parts.is_contiguous());
        let rebuilt = from_cube_handle(parts.handle, &[3, 11], DType::I32, device).unwrap();
        assert_eq!(rebuilt.shape(), vec![3, 11]);
        assert_eq!(rebuilt.to_data().unwrap().bytes, bytes, "{device}");

        // A CubeCL tensor has no flex view, and a flex tensor no CubeCL parts.
        assert!(with_flex_bytes(&tensor, |_| ()).is_err());
        let on_cpu = upload_words(bytes.clone(), DeviceId::Cpu).unwrap();
        assert!(cube_parts(&on_cpu).is_err());
    }
}

/// `flat_cube_parts` on every GPU: a contiguous tensor's own buffer (shared, nothing copied), and
/// a strided one laid out row-major in a new buffer on the same device, both as one rank-1
/// binding the quant kernels read by flat index.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn flat_parts_of_contiguous_and_strided_tensors() {
    for device in gpu_devices() {
        let values: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let data = TensorData::new(
            DType::F32,
            vec![4, 6],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap();
        let tensor = DynTensor::from_data(&data, device).unwrap();
        let flat = flat_cube_parts(&tensor).unwrap();
        assert_eq!(flat.shape, vec![24], "{device}");
        assert_eq!(flat.strides, vec![1], "{device}");
        assert!(flat.is_contiguous(), "{device}");
        // The same buffer: a contiguous reshape shares it.
        assert_eq!(
            flat.handle.size(),
            cube_parts(&tensor).unwrap().handle.size(),
            "{device}"
        );

        // Strided: a transpose is copied into a contiguous buffer, in row-major order.
        let transposed = tensor.clone().transpose(0, 1).unwrap();
        let flat = flat_cube_parts(&transposed).unwrap();
        assert_eq!(flat.shape, vec![24], "{device}");
        let read = from_cube_handle(flat.handle, &[6, 4], DType::F32, device).unwrap();
        assert_eq!(
            read.to_data().unwrap().bytes,
            transposed.to_data().unwrap().bytes,
            "{device}: the flat buffer is the transposed tensor row-major"
        );
    }
}

/// The largest buffer is `max_page_size` rounded down to the memory alignment (M3-7): the Iris
/// Xe's unaligned `maxStorageBufferRange` gives the limit CubeCL's default pool actually
/// accepts, an aligned page size is unchanged, and a page below one alignment unit is none.
#[test]
fn largest_buffer_rounds_down_to_the_alignment() {
    // Iris Xe (Vulkan, Intel 32.0.101.7092): maxStorageBufferRange 1,073,741,820, alignment 64.
    assert_eq!(largest_buffer(1_073_741_820, 64), Some(1_073_741_760));
    // lavapipe: 128 MiB, aligned (alignment 32).
    assert_eq!(largest_buffer(128 << 20, 32), Some(128 << 20));
    // cuda:0 on the reference machine: 1535.88 MiB with alignment 512.
    let cuda = 1_610_481_664u64;
    assert_eq!(largest_buffer(cuda, 512), Some((cuda / 512 * 512) as usize));
    assert_eq!(largest_buffer(63, 64), None);
    assert_eq!(largest_buffer(0, 64), None);
    assert_eq!(largest_buffer(100, 0), Some(100));
    // CubeCL rounds a request up to the alignment and accepts it iff that fits the rounded
    // limit: every request strictly below the rounded limit does.
    let limit = largest_buffer(1_073_741_820, 64).unwrap() as u64;
    for request in [limit - 64, limit - 1, limit - 4] {
        assert!(request.next_multiple_of(64) <= limit, "{request}");
    }
    // The raw limit let these through, and CubeCL refused them.
    for request in [limit + 1, 1_073_741_819, 1_073_741_820] {
        assert!(request.next_multiple_of(64) > limit, "{request}");
    }
}
