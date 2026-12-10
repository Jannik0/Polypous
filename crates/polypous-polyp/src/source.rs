//! Model sources, `docs/specs/polyp-format.md` §6: a GGUF file or a Hugging Face directory, opened
//! through `polypous-formats`. Only headers and metadata are read; tensor data never is.

use std::cell::OnceCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use polypous_formats::gguf::{self, GgmlType, GgufFile, MetadataValue};
use polypous_formats::safetensors::{self, SafetensorsFile, ShardedSafetensors};
use polypous_ir::json::Value;
use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::diag::{Code, Diagnostic};
use crate::expr::ModelQuery;
use crate::json::{self, JsonLimits};
use crate::limits::*;
use crate::model::SourceKind;

/// A tensor's storage dtype (graph-ir.md §2.2), as the resolved weight map names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageDtype {
    /// 32-bit float.
    F32,
    /// IEEE binary16.
    F16,
    /// bfloat16.
    Bf16,
    /// Any other GGUF type (quantized, or a non-float or unsupported element type).
    Ggml(GgmlType),
    /// Any other safetensors dtype.
    Safetensors(safetensors::Dtype),
}

/// What the runtime does with a storage dtype (runtime.md §2 step 2, formats.md §2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightClass {
    /// `F32`, `F16`, `BF16`.
    Float,
    /// A native quantized format, kept quantized: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
    Native,
    /// A GGUF type dequantized when loading (owner decision D5).
    Fallback,
    /// A float or quantized type that can't be loaded.
    Unsupported,
    /// An integer or boolean type.
    NonFloat,
}

impl StorageDtype {
    fn from_ggml(t: GgmlType) -> StorageDtype {
        match t {
            GgmlType::F32 => StorageDtype::F32,
            GgmlType::F16 => StorageDtype::F16,
            GgmlType::BF16 => StorageDtype::Bf16,
            other => StorageDtype::Ggml(other),
        }
    }

    fn from_safetensors(d: safetensors::Dtype) -> StorageDtype {
        match d {
            safetensors::Dtype::F32 => StorageDtype::F32,
            safetensors::Dtype::F16 => StorageDtype::F16,
            safetensors::Dtype::BF16 => StorageDtype::Bf16,
            other => StorageDtype::Safetensors(other),
        }
    }

    /// The lower-case name (`"f32"`, `"q4_k"`, `"i64"`), as `ModelInfo` and the validation report
    /// print it (public-api.md §1.5).
    pub fn name(self) -> String {
        match self {
            StorageDtype::F32 => "f32".into(),
            StorageDtype::F16 => "f16".into(),
            StorageDtype::Bf16 => "bf16".into(),
            StorageDtype::Ggml(t) => t.name().to_ascii_lowercase(),
            StorageDtype::Safetensors(d) => d.name().to_ascii_lowercase(),
        }
    }

    /// What the runtime does with it.
    pub fn class(self) -> WeightClass {
        match self {
            StorageDtype::F32 | StorageDtype::F16 | StorageDtype::Bf16 => WeightClass::Float,
            StorageDtype::Ggml(t) => match t {
                GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                    WeightClass::Native
                }
                GgmlType::I8 | GgmlType::I16 | GgmlType::I32 | GgmlType::I64 => {
                    WeightClass::NonFloat
                }
                GgmlType::Q8_1
                | GgmlType::Q8_K
                | GgmlType::Q1_0
                | GgmlType::Q2_0
                | GgmlType::F8_E4M3
                | GgmlType::F64 => WeightClass::Unsupported,
                _ => WeightClass::Fallback,
            },
            StorageDtype::Safetensors(d) => match d {
                safetensors::Dtype::Bool
                | safetensors::Dtype::U8
                | safetensors::Dtype::I8
                | safetensors::Dtype::I16
                | safetensors::Dtype::U16
                | safetensors::Dtype::I32
                | safetensors::Dtype::U32
                | safetensors::Dtype::I64
                | safetensors::Dtype::U64 => WeightClass::NonFloat,
                _ => WeightClass::Unsupported,
            },
        }
    }

    /// Whether the tensor is quantized (stored in blocks of more than one element).
    pub fn is_quantized(self) -> bool {
        matches!(self, StorageDtype::Ggml(t) if t.block_size() > 1)
    }

    /// Elements per block and bytes per block (1 element for element types).
    pub fn block(self) -> (u64, u64) {
        match self {
            StorageDtype::F32 => (1, 4),
            StorageDtype::F16 | StorageDtype::Bf16 => (1, 2),
            StorageDtype::Ggml(t) => (t.block_size() as u64, t.block_bytes() as u64),
            StorageDtype::Safetensors(d) => (1, (d.bits() as u64).div_ceil(8)),
        }
    }
}

impl fmt::Display for StorageDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// A tensor of a model source: header metadata only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTensor {
    /// The tensor's name in the file.
    pub name: String,
    /// The storage dtype.
    pub storage: StorageDtype,
    /// The shape in graph order (GGUF's reversed `ne` undone).
    pub shape: Vec<u64>,
    /// The file holding the tensor.
    pub file: PathBuf,
    /// The data's absolute byte range in the file.
    pub byte_range: Range<u64>,
}

/// Why a model source couldn't be opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenErrorKind {
    /// A file can't be read (`Io`).
    Io,
    /// Neither a GGUF file nor an HF directory, or a GGUF file Polypous doesn't support
    /// (`UnsupportedModel`).
    Unsupported,
    /// A malformed GGUF or safetensors file (`InvalidInput`).
    Malformed,
}

/// An error opening a model source (public-api.md §1.5, "Errors").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenError {
    /// The class.
    pub kind: OpenErrorKind,
    /// What went wrong.
    pub message: String,
    /// The file concerned.
    pub file: Option<PathBuf>,
    /// The tensor concerned.
    pub tensor: Option<String>,
}

/// Opening a model source failed: an error, or diagnostics (a missing or malformed
/// `config.json`, a missing weight file, §6.2).
#[derive(Debug, Clone, PartialEq)]
pub enum OpenFailure {
    /// An error (`Io`, `UnsupportedModel`, `InvalidInput`).
    Error(OpenError),
    /// The model doesn't fit: `metadata_missing`, `metadata_type`.
    Diagnostic(Diagnostic),
}

/// The format a model source is opened as (public-api.md §1.5, `ModelSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceFormat {
    /// `hf` for a directory, `gguf` for a file starting with `GGUF`.
    #[default]
    Auto,
    /// A GGUF file.
    Gguf,
    /// A Hugging Face directory.
    Hf,
}

enum Inner {
    Gguf(Box<GgufFile>),
    Hf {
        config: Value,
        tokenizer_json: Option<(PathBuf, u64)>,
    },
}

/// An opened model source (§6).
pub struct ModelSource {
    kind: SourceKind,
    path: PathBuf,
    inner: Inner,
    tensors: Vec<SourceTensor>,
    index: HashMap<String, usize>,
    vocab: OnceCell<Result<u64, Diagnostic>>,
}

impl fmt::Debug for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelSource")
            .field("kind", &self.kind)
            .field("path", &self.path)
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

fn io_error(path: &Path, e: &std::io::Error) -> OpenFailure {
    OpenFailure::Error(OpenError {
        kind: OpenErrorKind::Io,
        message: format!("could not read {}: {e}", path.display()),
        file: Some(path.to_path_buf()),
        tensor: None,
    })
}

fn gguf_error(path: &Path, e: gguf::Error) -> OpenFailure {
    let tensor = e.tensor().map(str::to_string);
    let kind = match e.kind() {
        gguf::ErrorKind::Io(_) => OpenErrorKind::Io,
        gguf::ErrorKind::UnsupportedVersion { .. }
        | gguf::ErrorKind::BigEndian { .. }
        | gguf::ErrorKind::UnknownGgmlType { .. }
        | gguf::ErrorKind::SplitFile { .. } => OpenErrorKind::Unsupported,
        _ => OpenErrorKind::Malformed,
    };
    OpenFailure::Error(OpenError {
        kind,
        message: format!("{}: {e}", path.display()),
        file: Some(
            e.path()
                .map_or_else(|| path.to_path_buf(), Path::to_path_buf),
        ),
        tensor,
    })
}

fn safetensors_error(path: &Path, e: safetensors::Error) -> OpenFailure {
    let kind = match e.kind() {
        safetensors::ErrorKind::Io(_) => OpenErrorKind::Io,
        _ => OpenErrorKind::Malformed,
    };
    let file = e
        .path()
        .map_or_else(|| path.to_path_buf(), Path::to_path_buf);
    OpenFailure::Error(OpenError {
        kind,
        message: format!("{}: {e}", file.display()),
        file: Some(file),
        tensor: e.tensor().map(str::to_string),
    })
}

/// Reads a small JSON file of an HF directory (§6.2): at most `max` bytes, a UTF-8 JSON object,
/// nesting ≤ 128, no duplicate keys. `Ok(None)` if it doesn't exist.
fn read_json_file(path: &Path, max: u64, name: &str) -> Result<Option<Value>, OpenFailure> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(path, &e)),
    };
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| io_error(path, &e))?;
    let bad = |message: String| {
        OpenFailure::Diagnostic(
            Diagnostic::error(Code::MetadataType, "", format!("{name}: {message}"))
                .with_tensor(path.display().to_string()),
        )
    };
    if bytes.len() as u64 > max {
        return Err(bad(format!("larger than {max} bytes")));
    }
    let limits = JsonLimits {
        max_bytes: max as usize,
        max_values: usize::MAX,
        max_depth: MAX_JSON_DEPTH,
    };
    let value = json::parse(&bytes, limits).map_err(|e| bad(e.message().to_string()))?;
    if !matches!(value, Value::Object(_)) {
        return Err(bad("not a JSON object".into()));
    }
    let mut diags = crate::diag::Diagnostics::default();
    if json::check_keys_and_strings(&value, "", usize::MAX, &mut diags) {
        let first = diags
            .items
            .first()
            .map(|d| d.message.clone())
            .unwrap_or_default();
        return Err(bad(first));
    }
    Ok(Some(value))
}

/// The 8-byte header length of a safetensors file: the data starts at `8 + n`.
fn safetensors_data_start(path: &Path) -> Result<u64, OpenFailure> {
    let mut f = File::open(path).map_err(|e| io_error(path, &e))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| io_error(path, &e))?;
    // The reader validated the header length against the file size.
    Ok(8u64.saturating_add(u64::from_le_bytes(len)))
}

fn safetensors_tensors(
    file: &SafetensorsFile,
    path: &Path,
    out: &mut Vec<SourceTensor>,
) -> Result<(), OpenFailure> {
    let start = safetensors_data_start(path)?;
    for name in file.names() {
        let Some(info) = file.info(name) else {
            continue;
        };
        let (begin, end) = info.data_offsets();
        out.push(SourceTensor {
            name: name.to_string(),
            storage: StorageDtype::from_safetensors(info.dtype()),
            shape: info.shape().iter().map(|&d| d as u64).collect(),
            file: path.to_path_buf(),
            byte_range: start.saturating_add(begin as u64)..start.saturating_add(end as u64),
        });
    }
    Ok(())
}

impl ModelSource {
    /// Opens a model source (§6, §12 step 1): the GGUF header, or `config.json`, the safetensors
    /// headers and the tokenizer file's size.
    ///
    /// # Errors
    ///
    /// [`OpenFailure::Error`] for an unreadable, unknown, unsupported or malformed file;
    /// [`OpenFailure::Diagnostic`] for a missing or malformed `config.json` or a missing weight file.
    pub fn open(path: &Path, format: SourceFormat) -> Result<ModelSource, OpenFailure> {
        let kind = match format {
            SourceFormat::Gguf => SourceKind::Gguf,
            SourceFormat::Hf => SourceKind::Hf,
            SourceFormat::Auto => {
                let meta = std::fs::metadata(path).map_err(|e| io_error(path, &e))?;
                if meta.is_dir() {
                    SourceKind::Hf
                } else {
                    let mut magic = [0u8; 4];
                    let mut f = File::open(path).map_err(|e| io_error(path, &e))?;
                    let n = f.read(&mut magic).map_err(|e| io_error(path, &e))?;
                    if n == 4 && &magic == b"GGUF" {
                        SourceKind::Gguf
                    } else {
                        return Err(OpenFailure::Error(OpenError {
                            kind: OpenErrorKind::Unsupported,
                            message: format!(
                                "unknown model format: {} is neither a directory nor a GGUF file",
                                path.display()
                            ),
                            file: Some(path.to_path_buf()),
                            tensor: None,
                        }));
                    }
                }
            }
        };
        match kind {
            SourceKind::Gguf => Self::open_gguf(path),
            SourceKind::Hf => Self::open_hf(path),
        }
    }

    fn open_gguf(path: &Path) -> Result<ModelSource, OpenFailure> {
        let file = GgufFile::open(path).map_err(|e| gguf_error(path, e))?;
        let tensors = file
            .tensors()
            .map(|t| SourceTensor {
                name: t.name().to_string(),
                storage: StorageDtype::from_ggml(t.ggml_type()),
                shape: t.shape().iter().map(|&d| d as u64).collect(),
                file: path.to_path_buf(),
                byte_range: t.byte_range(),
            })
            .collect();
        Ok(Self::new(
            SourceKind::Gguf,
            path,
            Inner::Gguf(Box::new(file)),
            tensors,
        ))
    }

    fn open_hf(dir: &Path) -> Result<ModelSource, OpenFailure> {
        let config_path = dir.join("config.json");
        let config =
            read_json_file(&config_path, MAX_HF_JSON_BYTES, "config.json")?.ok_or_else(|| {
                OpenFailure::Diagnostic(
                    Diagnostic::error(
                        Code::MetadataMissing,
                        "",
                        format!("the model directory {} has no config.json", dir.display()),
                    )
                    .with_tensor(config_path.display().to_string()),
                )
            })?;
        let index_path = dir.join("model.safetensors.index.json");
        let single_path = dir.join("model.safetensors");
        let mut tensors = Vec::new();
        if index_path.is_file() {
            let size = std::fs::metadata(&index_path)
                .map_err(|e| io_error(&index_path, &e))?
                .len();
            if size > MAX_HF_JSON_BYTES {
                return Err(OpenFailure::Diagnostic(
                    Diagnostic::error(
                        Code::MetadataType,
                        "",
                        format!(
                            "model.safetensors.index.json is larger than {MAX_HF_JSON_BYTES} bytes"
                        ),
                    )
                    .with_tensor(index_path.display().to_string()),
                ));
            }
            let sharded = ShardedSafetensors::open(&index_path)
                .map_err(|e| safetensors_error(&index_path, e))?;
            for shard in sharded.shards() {
                let shard_path = shard.path().map(Path::to_path_buf).unwrap_or_default();
                safetensors_tensors(shard, &shard_path, &mut tensors)?;
            }
            // Only tensors the index names belong to the checkpoint.
            tensors.retain(|t| sharded.contains(&t.name));
        } else if single_path.is_file() {
            let file = SafetensorsFile::open(&single_path)
                .map_err(|e| safetensors_error(&single_path, e))?;
            safetensors_tensors(&file, &single_path, &mut tensors)?;
        } else {
            return Err(OpenFailure::Diagnostic(
                Diagnostic::error(
                    Code::MetadataMissing,
                    "",
                    format!(
                        "the model directory {} has neither model.safetensors.index.json nor model.safetensors (other weight files are never read)",
                        dir.display()
                    ),
                )
                .with_tensor(single_path.display().to_string()),
            ));
        }
        let tok_path = dir.join("tokenizer.json");
        let tokenizer_json = match std::fs::metadata(&tok_path) {
            Ok(m) if m.is_file() => Some((tok_path, m.len())),
            _ => None,
        };
        Ok(Self::new(
            SourceKind::Hf,
            dir,
            Inner::Hf {
                config,
                tokenizer_json,
            },
            tensors,
        ))
    }

    fn new(kind: SourceKind, path: &Path, inner: Inner, tensors: Vec<SourceTensor>) -> ModelSource {
        let index = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        ModelSource {
            kind,
            path: path.to_path_buf(),
            inner,
            tensors,
            index,
            vocab: OnceCell::new(),
        }
    }

    /// `gguf` or `hf`.
    pub fn kind(&self) -> SourceKind {
        self.kind
    }

    /// The path the source was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Every tensor, in file order (shards in name order).
    pub fn tensors(&self) -> &[SourceTensor] {
        &self.tensors
    }

    /// The tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// The GGUF file, for a GGUF source.
    pub fn gguf(&self) -> Option<&GgufFile> {
        match &self.inner {
            Inner::Gguf(f) => Some(f),
            Inner::Hf { .. } => None,
        }
    }

    /// `config.json`, for an HF source.
    pub fn config(&self) -> Option<&Value> {
        match &self.inner {
            Inner::Hf { config, .. } => Some(config),
            Inner::Gguf(_) => None,
        }
    }

    /// `tokenizer.json`'s path and size, for an HF source that has one.
    pub fn tokenizer_json(&self) -> Option<(&Path, u64)> {
        match &self.inner {
            Inner::Hf {
                tokenizer_json: Some((p, size)),
                ..
            } => Some((p, *size)),
            _ => None,
        }
    }

    /// A GGUF metadata value.
    pub fn gguf_meta(&self, key: &str) -> Option<MetadataValue<'_>> {
        self.gguf().and_then(|f| f.get(key))
    }

    /// A `config.json` value by key path (§6.2): `None` if absent or null.
    pub fn config_path(&self, path: &str) -> Option<&Value> {
        let mut current = self.config()?;
        for segment in path.split('.') {
            if segment.is_empty() {
                return None;
            }
            current = json::get(current, segment)?;
        }
        (!matches!(current, Value::Null)).then_some(current)
    }

    /// `@tokenizer.vocab_size` (§5.6): GGUF: the length of `tokenizer.ggml.tokens`; HF: one more
    /// than the largest id in `tokenizer.json`. Read once.
    ///
    /// # Errors
    ///
    /// `metadata_missing` if the source has no tokenizer, `metadata_type` if it's malformed.
    pub fn tokenizer_vocab_size(&self) -> Result<u64, Diagnostic> {
        self.vocab.get_or_init(|| self.read_vocab_size()).clone()
    }

    fn read_vocab_size(&self) -> Result<u64, Diagnostic> {
        match &self.inner {
            Inner::Gguf(f) => match f.get("tokenizer.ggml.tokens") {
                Some(MetadataValue::Array(a)) => Ok(a.len() as u64),
                Some(other) => Err(Diagnostic::error(
                    Code::MetadataType,
                    "",
                    format!(
                        "`tokenizer.ggml.tokens` is {}, not an array of strings",
                        other.value_type().name()
                    ),
                )),
                None => Err(Diagnostic::error(
                    Code::MetadataMissing,
                    "",
                    "the GGUF file has no tokenizer (`tokenizer.ggml.tokens`)",
                )),
            },
            Inner::Hf { tokenizer_json, .. } => {
                let Some((path, size)) = tokenizer_json else {
                    return Err(Diagnostic::error(
                        Code::MetadataMissing,
                        "",
                        "the model directory has no tokenizer.json",
                    ));
                };
                let bad = |m: String| {
                    Diagnostic::error(Code::MetadataType, "", format!("tokenizer.json: {m}"))
                        .with_tensor(path.display().to_string())
                };
                if *size > MAX_TOKENIZER_JSON_BYTES {
                    return Err(bad(format!("larger than {MAX_TOKENIZER_JSON_BYTES} bytes")));
                }
                let bytes = std::fs::read(path).map_err(|e| bad(e.to_string()))?;
                max_token_id(&bytes)
                    .map_err(bad)?
                    .map(|m| m + 1)
                    .ok_or_else(|| bad("no token ids".into()))
            }
        }
    }

    /// Whether `match` key `key` (a GGUF key or an HF key path) is present.
    pub fn has_meta(&self, key: &str) -> bool {
        match &self.inner {
            Inner::Gguf(f) => f.get(key).is_some(),
            Inner::Hf { .. } => self.config_path(key).is_some(),
        }
    }
}

impl ModelQuery for ModelSource {
    fn source(&self) -> &'static str {
        self.kind.as_str()
    }

    fn has_meta(&self, key: &str) -> bool {
        ModelSource::has_meta(self, key)
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn tensor_shape(&self, name: &str) -> Option<Vec<u64>> {
        self.tensor(name).map(|t| t.shape.clone())
    }
}

/// The largest token id of `tokenizer.json` (the model vocabulary and the added tokens), read
/// without building a tree: the nesting is checked first, then only ids are kept.
fn max_token_id(bytes: &[u8]) -> Result<Option<u64>, String> {
    let limits = JsonLimits {
        max_bytes: MAX_TOKENIZER_JSON_BYTES as usize,
        max_values: usize::MAX,
        max_depth: MAX_JSON_DEPTH,
    };
    json::prescan_only(bytes, limits).map_err(|e| e.message().to_string())?;
    let mut de = serde_json::Deserializer::from_slice(bytes);
    de.disable_recursion_limit();
    let max = (&mut de)
        .deserialize_map(RootVisitor)
        .map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    Ok(max)
}

fn bump(max: &mut Option<u64>, id: u64) {
    *max = Some(max.map_or(id, |m| m.max(id)));
}

struct RootVisitor;

impl<'de> Visitor<'de> for RootVisitor {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tokenizer.json object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<u64>, A::Error> {
        let mut max = None;
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "model" => {
                    if let Some(m) = map.next_value_seed(ModelSeed)? {
                        bump(&mut max, m);
                    }
                }
                "added_tokens" => {
                    if let Some(m) = map.next_value_seed(AddedSeed)? {
                        bump(&mut max, m);
                    }
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(max)
    }
}

struct ModelSeed;

impl<'de> DeserializeSeed<'de> for ModelSeed {
    type Value = Option<u64>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Option<u64>, D::Error> {
        d.deserialize_any(ModelSeed)
    }
}

impl<'de> Visitor<'de> for ModelSeed {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the tokenizer model")
    }

    fn visit_unit<E>(self) -> Result<Option<u64>, E> {
        Ok(None)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<u64>, A::Error> {
        let mut max = None;
        while let Some(key) = map.next_key::<String>()? {
            if key == "vocab" {
                if let Some(m) = map.next_value_seed(VocabSeed)? {
                    bump(&mut max, m);
                }
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(max)
    }
}

struct VocabSeed;

impl<'de> DeserializeSeed<'de> for VocabSeed {
    type Value = Option<u64>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Option<u64>, D::Error> {
        d.deserialize_any(VocabSeed)
    }
}

impl<'de> Visitor<'de> for VocabSeed {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a vocabulary")
    }

    /// BPE/WordPiece: token → id.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<u64>, A::Error> {
        let mut max = None;
        while let Some((_, id)) = map.next_entry::<IgnoredAny, u64>()? {
            bump(&mut max, id);
        }
        Ok(max)
    }

    /// Unigram: `[[token, score], …]`, ids by position.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Option<u64>, A::Error> {
        let mut n: u64 = 0;
        while seq.next_element::<IgnoredAny>()?.is_some() {
            n += 1;
        }
        Ok(n.checked_sub(1))
    }
}

struct AddedSeed;

impl<'de> DeserializeSeed<'de> for AddedSeed {
    type Value = Option<u64>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Option<u64>, D::Error> {
        d.deserialize_any(AddedSeed)
    }
}

impl<'de> Visitor<'de> for AddedSeed {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the added tokens")
    }

    fn visit_unit<E>(self) -> Result<Option<u64>, E> {
        Ok(None)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Option<u64>, A::Error> {
        let mut max = None;
        while let Some(id) = seq.next_element_seed(AddedTokenSeed)? {
            if let Some(id) = id {
                bump(&mut max, id);
            }
        }
        Ok(max)
    }
}

struct AddedTokenSeed;

impl<'de> DeserializeSeed<'de> for AddedTokenSeed {
    type Value = Option<u64>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Option<u64>, D::Error> {
        d.deserialize_map(AddedTokenSeed)
    }
}

impl<'de> Visitor<'de> for AddedTokenSeed {
    type Value = Option<u64>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an added token")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<u64>, A::Error> {
        let mut id = None;
        while let Some(key) = map.next_key::<String>()? {
            if key == "id" {
                id = Some(map.next_value::<u64>()?);
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_size_from_tokenizer_json() {
        let t = br#"{"version": "1.0", "added_tokens": [{"id": 511, "content": "<x>"}, {"id": 3}],
                    "model": {"type": "BPE", "vocab": {"a": 0, "b": 700}, "merges": []}}"#;
        assert_eq!(max_token_id(t), Ok(Some(700)));
        let t = br#"{"model": {"vocab": [["a", 0.0], ["b", -1.0]]}, "added_tokens": []}"#;
        assert_eq!(max_token_id(t), Ok(Some(1)));
        assert_eq!(max_token_id(br#"{"model": null}"#), Ok(None));
        assert!(max_token_id(b"[]").is_err());
        let deep = format!("{{\"x\": {}{}}}", "[".repeat(200), "]".repeat(200));
        assert!(max_token_id(deep.as_bytes()).is_err());
    }

    #[test]
    fn storage_classes() {
        assert_eq!(
            StorageDtype::Ggml(GgmlType::Q4_K).class(),
            WeightClass::Native
        );
        assert_eq!(
            StorageDtype::Ggml(GgmlType::Q3_K).class(),
            WeightClass::Fallback
        );
        assert_eq!(
            StorageDtype::Ggml(GgmlType::Q8_1).class(),
            WeightClass::Unsupported
        );
        assert_eq!(
            StorageDtype::Ggml(GgmlType::I32).class(),
            WeightClass::NonFloat
        );
        assert_eq!(
            StorageDtype::Safetensors(safetensors::Dtype::F64).class(),
            WeightClass::Unsupported
        );
        assert_eq!(
            StorageDtype::Safetensors(safetensors::Dtype::I64).class(),
            WeightClass::NonFloat
        );
        assert_eq!(StorageDtype::from_ggml(GgmlType::BF16), StorageDtype::Bf16);
        assert_eq!(StorageDtype::Ggml(GgmlType::Q6_K).name(), "q6_k");
        assert_eq!(StorageDtype::Ggml(GgmlType::IQ4_XS).name(), "iq4_xs");
    }
}
