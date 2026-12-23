//! The out-of-memory classification of device errors (runtime.md §5, "Device out of memory").

use super::*;

#[test]
fn messages_classify_as_out_of_memory_or_backend() {
    let cases = [
        (
            "An error happened during execution\nCaused by:\n  An IO error happened\nCaused by:\n  out of device memory allocating 430940160 bytes\n",
            true,
        ),
        ("can't allocate buffer of size: 4294967296\n", true),
        (
            "A launch error happened\nCaused by:\n  An out-of-memory error happened during launch\nCaused by:\n  x",
            true,
        ),
        ("A validation error happened during execution", false),
        ("The device is poisoned", false),
        ("out of memory", false),
    ];
    for (text, oom) in cases {
        assert_eq!(is_out_of_memory_message(text), oom, "{text}");
        match from_message(text.to_string(), DeviceId::Cpu) {
            TensorError::OutOfMemory { device, message } => {
                assert!(oom, "{text}");
                assert_eq!(device, "cpu");
                assert_eq!(message, text);
            }
            TensorError::Backend { message } => {
                assert!(!oom, "{text}");
                assert_eq!(message, text);
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The message texts are CubeCL's own: each variant's `Display` contains its marker, and the
/// variant classifier agrees, through the wrappers a read or a buffer check returns.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
fn cubecl_variants_and_their_messages_agree() {
    use cubecl::server::{IoError, LaunchError, ServerError};
    let oom = || {
        ServerError::Io(IoError::OutOfMemory {
            size: 430_940_160,
            backtrace: Default::default(),
        })
    };
    let cases = [
        (oom(), true),
        (
            ServerError::Io(IoError::BufferTooBig {
                size: 1 << 32,
                backtrace: Default::default(),
            }),
            true,
        ),
        (
            ServerError::Launch(LaunchError::OutOfMemory {
                reason: "x".into(),
                backtrace: Default::default(),
            }),
            true,
        ),
        (
            ServerError::Several {
                errors: vec![
                    ServerError::Validation {
                        message: "v".into(),
                        backtrace: Default::default(),
                    },
                    oom(),
                ],
                backtrace: Default::default(),
            },
            true,
        ),
        (
            ServerError::Io(IoError::PageSizesExhausted {
                size: 1,
                backtrace: Default::default(),
            }),
            false,
        ),
        (
            ServerError::Validation {
                message: "v".into(),
                backtrace: Default::default(),
            },
            false,
        ),
    ];
    for (err, expected) in cases {
        let text = err.to_string();
        assert_eq!(is_out_of_memory(&err), expected, "{text}");
        assert_eq!(is_out_of_memory_message(&text), expected, "{text}");
        let classified = from_server_error(&err, DeviceId::Cpu);
        assert_eq!(
            matches!(classified, TensorError::OutOfMemory { .. }),
            expected,
            "{text}"
        );
    }
}
