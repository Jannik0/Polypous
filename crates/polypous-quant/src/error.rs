//! Errors of `polypous-quant` (`docs/specs/quantization.md` §3, "Errors").

use std::fmt;

use polypous_backend::TensorError;

/// What went wrong, for callers that map quant errors to their own kinds (the runtime maps them to
/// `WeightShape`, `WeightTooLarge`, `InvalidInput`, `OutOfMemory` and `Backend`, runtime.md §2
/// and §5). The [`Error`]'s message names the values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuantErrorKind {
    /// A shape breaks the invariants of quantization.md §3: rank 0, a zero dim, or a row length
    /// that isn't a multiple of the block size.
    InvalidShape,
    /// A size (`rows`, `row_bytes`, the byte or element count of the tensor or of an output)
    /// doesn't fit in `usize`.
    SizeOverflow,
    /// The block bytes don't have the length the shape and format need, or a shared host range
    /// lies outside its buffer.
    LayoutMismatch,
    /// One row is too large for the device's largest buffer (the chunk rule gives `R = 0`).
    RowTooLarge,
    /// An op's output would not be strictly below the device's largest buffer.
    OutputTooLarge,
    /// An input's shape doesn't fit the op (`x`'s last dim, `bias`, the output rank).
    ShapeMismatch,
    /// An input's dtype doesn't fit the op.
    DtypeMismatch,
    /// The inputs and the weight are on different devices.
    DeviceMismatch,
    /// An id of `qget_rows` is outside `[0, rows)`.
    IndexOutOfRange,
    /// A host buffer couldn't be allocated.
    AllocationFailed,
    /// An error from a `DynTensor` operation, a kernel launch, or a device without kernels for
    /// the op; [`Error::source`](std::error::Error::source) gives the backend error if there is
    /// one.
    Backend,
}

impl QuantErrorKind {
    /// The kind's name, as quantization.md §3 writes it.
    pub fn name(self) -> &'static str {
        match self {
            QuantErrorKind::InvalidShape => "InvalidShape",
            QuantErrorKind::SizeOverflow => "SizeOverflow",
            QuantErrorKind::LayoutMismatch => "LayoutMismatch",
            QuantErrorKind::RowTooLarge => "RowTooLarge",
            QuantErrorKind::OutputTooLarge => "OutputTooLarge",
            QuantErrorKind::ShapeMismatch => "ShapeMismatch",
            QuantErrorKind::DtypeMismatch => "DtypeMismatch",
            QuantErrorKind::DeviceMismatch => "DeviceMismatch",
            QuantErrorKind::IndexOutOfRange => "IndexOutOfRange",
            QuantErrorKind::AllocationFailed => "AllocationFailed",
            QuantErrorKind::Backend => "Backend",
        }
    }
}

impl fmt::Display for QuantErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An error from building a quantized tensor or running a quantized op
/// (`docs/specs/quantization.md` §3). Carries the [`QuantErrorKind`], a message that names the
/// values, and for [`QuantErrorKind::Backend`] the backend error.
///
/// One pointer wide (the contents are boxed), so `Result<T, Error>` stays small.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(Box<Inner>);

#[derive(Debug, Clone, PartialEq, Eq)]
struct Inner {
    kind: QuantErrorKind,
    message: String,
    source: Option<TensorError>,
}

impl Error {
    /// An error of `kind` with `message`.
    pub(crate) fn new(kind: QuantErrorKind, message: impl Into<String>) -> Self {
        Error(Box::new(Inner {
            kind,
            message: message.into(),
            source: None,
        }))
    }

    /// A [`QuantErrorKind::Backend`] error caused by `source`, while doing `what`.
    pub(crate) fn backend(what: impl Into<String>, source: TensorError) -> Self {
        Error(Box::new(Inner {
            kind: QuantErrorKind::Backend,
            message: what.into(),
            source: Some(source),
        }))
    }

    /// A [`QuantErrorKind::AllocationFailed`] error for `bytes` bytes of `what`.
    pub(crate) fn allocation(what: &str, bytes: usize) -> Self {
        Error::new(
            QuantErrorKind::AllocationFailed,
            format!("could not allocate {bytes} bytes for {what}"),
        )
    }

    /// A [`QuantErrorKind::SizeOverflow`] error for `what`.
    pub(crate) fn overflow(what: impl fmt::Display) -> Self {
        Error::new(
            QuantErrorKind::SizeOverflow,
            format!("{what} overflows usize"),
        )
    }

    /// What went wrong.
    pub fn kind(&self) -> QuantErrorKind {
        self.0.kind
    }

    /// The message, naming the values (without the kind).
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// The backend error of a [`QuantErrorKind::Backend`] error, if there is one.
    pub fn backend_error(&self) -> Option<&TensorError> {
        self.0.source.as_ref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.0.kind, self.0.message)?;
        if let Some(source) = &self.0.source {
            write!(f, ": {source}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0
            .source
            .as_ref()
            .map(|source| source as &(dyn std::error::Error + 'static))
    }
}

/// Result type of `polypous-quant`.
pub type Result<T, E = Error> = std::result::Result<T, E>;
