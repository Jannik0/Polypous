//! The session calls of the generation loop (`docs/specs/pipelines.md` §2.6.4, §2.6.5 step 7):
//! one call with `io.tokens = [tokens]` and `io.past = [past]` in the graph's declared dtypes,
//! returning the logits of the last position as `f32`.
//!
//! [`Decoder`] is a crate-internal seam: the loop runs on [`RuntimeDecoder`] (a runtime
//! [`Session`]); the unit tests of `generate` also run it on a decoder that fails on demand with
//! the device errors (`Backend`, `OutOfMemory`) a CPU graph can't produce.

use std::sync::Arc;

use polypous_backend::{DType, DynTensor, TensorData};
use polypous_formats::{bf16_to_f32, f16_to_f32};
use polypous_ir::Dtype;
use polypous_runtime::{CancellationToken, Model, RunOptions, Session};

use crate::error::{PipelineError, PipelineErrorKind};

/// One session's graph calls.
pub(crate) trait Decoder {
    /// Runs `tokens` at `past` and returns the logits of the last position (at least `n_vocab`
    /// values). A cancelled call is a [`PipelineErrorKind::Cancelled`] error.
    fn call(
        &mut self,
        tokens: &[u32],
        past: usize,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, PipelineError>;

    /// `truncate(n)` (runtime.md §7.5).
    fn truncate(&mut self, n: usize) -> Result<(), PipelineError>;

    /// `reset()` (runtime.md §7.5).
    fn reset(&mut self) -> Result<(), PipelineError>;
}

/// The graph interface a session calls (polyp-format.md §11.2), checked against the model's
/// plan.
#[derive(Debug, Clone)]
pub(crate) struct GraphIo {
    pub tokens: String,
    pub tokens_dtype: Dtype,
    pub past: String,
    pub past_dtype: Dtype,
    pub logits: String,
    /// The state symbols a session binds: `context.dim`, and the batch symbol if it appears in a
    /// state shape.
    pub context_dim: String,
    pub batch_symbol: Option<String>,
}

/// A runtime session with the graph's interface.
pub(crate) struct RuntimeDecoder {
    pub session: Session,
    pub io: Arc<GraphIo>,
}

impl RuntimeDecoder {
    /// Creates the runtime session with `context.dim = max_context` and the batch symbol `1`
    /// (runtime.md §7.1).
    pub(crate) fn new(
        model: Arc<Model>,
        io: Arc<GraphIo>,
        max_context: u64,
    ) -> Result<RuntimeDecoder, PipelineError> {
        let device = model.plan().device().to_string();
        let mut dims: Vec<(&str, u64)> = vec![(io.context_dim.as_str(), max_context)];
        if let Some(b) = &io.batch_symbol {
            dims.push((b.as_str(), 1));
        }
        let session =
            Session::new(model, &dims).map_err(|e| PipelineError::from_runtime(&e, device))?;
        Ok(RuntimeDecoder { session, io })
    }

    fn device(&self) -> String {
        self.session.model().plan().device().to_string()
    }

    fn int_tensor(
        &self,
        dtype: Dtype,
        shape: Vec<u64>,
        values: &[i64],
    ) -> Result<DynTensor, PipelineError> {
        let (dt, bytes): (DType, Vec<u8>) = match dtype {
            Dtype::I32 => (
                DType::I32,
                values
                    .iter()
                    .flat_map(|&v| i32::try_from(v).unwrap_or(i32::MAX).to_le_bytes())
                    .collect(),
            ),
            _ => (
                DType::I64,
                values.iter().flat_map(|&v| v.to_le_bytes()).collect(),
            ),
        };
        let device = self.session.model().plan().device();
        TensorData::new(dt, shape, bytes)
            .and_then(|d| DynTensor::from_data(&d, device))
            .map_err(|e| {
                PipelineError::from_device("could not upload the inputs", &e, self.device())
            })
    }
}

/// Why [`last_logits`] failed: the device read (classified as runtime.md §5 says), or a shape or
/// dtype the logits can't have.
enum LogitsError {
    Read(polypous_backend::TensorError),
    Other(String),
}

impl From<String> for LogitsError {
    fn from(m: String) -> Self {
        LogitsError::Other(m)
    }
}

/// The logits of the last position, as `f32`.
fn last_logits(t: DynTensor) -> Result<Vec<f32>, LogitsError> {
    let shape = t.shape();
    // [b, 1, V] or [b, s, V] (polyp-format.md §11.2); b is 1.
    let t = match shape.as_slice() {
        [_, s, _] if *s > 1 => t.slice(1, s - 1, *s, 1).map_err(|e| e.to_string())?,
        [_, _, _] => t,
        other => {
            return Err(format!("the logits have shape {other:?}, not [b, s, V]").into());
        }
    };
    let data = t.into_data().map_err(LogitsError::Read)?;
    let v = match data.dtype {
        DType::F32 => data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        DType::F16 => data
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        DType::BF16 => data
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        other => {
            return Err(
                format!("the logits have dtype {}, not a float dtype", other.name()).into(),
            );
        }
    };
    Ok(v)
}

impl Decoder for RuntimeDecoder {
    fn call(
        &mut self,
        tokens: &[u32],
        past: usize,
        cancel: &CancellationToken,
    ) -> Result<Vec<f32>, PipelineError> {
        let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        let tokens_t = self.int_tensor(self.io.tokens_dtype, vec![1, ids.len() as u64], &ids)?;
        let past_t = self.int_tensor(
            self.io.past_dtype,
            vec![1],
            &[i64::try_from(past).unwrap_or(i64::MAX)],
        )?;
        let options = RunOptions {
            cancel: Some(cancel),
            trace: false,
        };
        let outputs = self
            .session
            .run(
                vec![
                    (self.io.tokens.clone(), tokens_t),
                    (self.io.past.clone(), past_t),
                ],
                None,
                &options,
            )
            .map_err(|e| PipelineError::from_runtime(&e, self.device()))?;
        let logits = outputs
            .into_iter()
            .find(|(n, _)| *n == self.io.logits)
            .map(|(_, t)| t)
            .ok_or_else(|| {
                PipelineError::internal(format!(
                    "the graph returned no output `{}`",
                    self.io.logits
                ))
            })?;
        last_logits(logits).map_err(|e| match e {
            LogitsError::Read(e) => {
                PipelineError::from_device("could not read the logits", &e, self.device())
            }
            LogitsError::Other(m) => PipelineError::new(
                PipelineErrorKind::Backend,
                format!("could not read the logits: {m}"),
            )
            .with_details(m),
        })
    }

    fn truncate(&mut self, n: usize) -> Result<(), PipelineError> {
        let device = self.device();
        self.session
            .truncate(n)
            .map_err(|e| PipelineError::from_runtime(&e, device))
    }

    fn reset(&mut self) -> Result<(), PipelineError> {
        let device = self.device();
        self.session
            .reset()
            .map_err(|e| PipelineError::from_runtime(&e, device))
    }
}
