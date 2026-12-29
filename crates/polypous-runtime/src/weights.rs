//! Weight loading (`docs/specs/runtime.md` §2), from a safetensors file or checkpoint or from a
//! resolved weight map (polyp-format.md §10.7):
//!
//! 1. strict name match;
//! 2. storage dtype (float, a native quantized format, a dequantize-on-load fallback type);
//! 3. shape (after the map's host transform) and a quantized tensor's row length;
//! 4. sizes with checked arithmetic, the entry's byte range against the file, and the device's
//!    largest buffer, all before any tensor data is read;
//! 5. – 8. the uploads, one param at a time in declaration order, with the cancellation check
//!    before and the progress callback after each: a quantized tensor kept quantized (ADR-0015:
//!    row chunks of `i32` words on a GPU, the file's bytes in place on the CPU), a dequantized one
//!    (another use, a host transform or a fallback type), a float one cast once; `freq_factors`
//!    read and checked before its upload;
//! 9. after each param's upload, one device sync that reports an error CubeCL deferred (a failed
//!    allocation: `OutOfMemory` naming the param), before the progress callback.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, TensorData, kernel_access};
use polypous_formats::gguf::{GgmlType, GgufFile};
use polypous_formats::safetensors::{
    Dtype as SafetensorsDtype, SafetensorsFile, ShardedSafetensors, TensorInfo, bf16_to_f32,
    f16_to_f32,
};
use polypous_ir::names::expand_prefix;
use polypous_polyp::source::{StorageDtype, WeightClass};
use polypous_polyp::weights::{
    HOST_TRANSFORM_ALLOCATION_FAILED, ResolvedTransform, ResolvedWeightMap, apply_host_transform,
};
use polypous_quant::{
    BlockType, HostBlocks, QChunk, QStorage, QTensor, QuantFormat, dequantize_host,
};

use crate::cancel::CancellationToken;
use crate::error::{Result, RuntimeError, WeightProblem};
use crate::ops::to_backend_dtype;
use crate::plan::{Block, Plan, StepKind};

/// A weight file: one safetensors file or a sharded checkpoint (formats.md §1, §1.5). Its header
/// (and index) is validated when it is opened.
#[derive(Debug)]
pub enum WeightFile {
    /// One `*.safetensors` file.
    Single(SafetensorsFile),
    /// A sharded checkpoint, opened through its `*.safetensors.index.json`.
    Sharded(ShardedSafetensors),
}

impl WeightFile {
    /// Opens `path`: a sharded checkpoint if the file name ends in `.index.json`, otherwise one
    /// safetensors file. Errors are [`RuntimeError::WeightFile`] (I/O, malformed or truncated
    /// file).
    pub fn open(path: impl AsRef<Path>) -> Result<WeightFile> {
        let path = path.as_ref();
        let sharded = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".index.json"));
        let opened = if sharded {
            ShardedSafetensors::open(path).map(WeightFile::Sharded)
        } else {
            SafetensorsFile::open(path).map(WeightFile::Single)
        };
        opened.map_err(|source| RuntimeError::WeightFile { source })
    }

    fn names(&self) -> Vec<&str> {
        match self {
            WeightFile::Single(f) => f.names().collect(),
            WeightFile::Sharded(f) => f.names().collect(),
        }
    }

    fn info(&self, name: &str) -> Option<&TensorInfo> {
        match self {
            WeightFile::Single(f) => f.info(name),
            WeightFile::Sharded(f) => f.info(name),
        }
    }

    fn data(&self, name: &str) -> Result<&[u8]> {
        let view = match self {
            WeightFile::Single(f) => f.tensor(name),
            WeightFile::Sharded(f) => f.tensor(name),
        };
        view.map(|v| v.data())
            .map_err(|source| RuntimeError::WeightFile { source })
    }
}

impl From<SafetensorsFile> for WeightFile {
    fn from(file: SafetensorsFile) -> Self {
        WeightFile::Single(file)
    }
}

impl From<ShardedSafetensors> for WeightFile {
    fn from(file: ShardedSafetensors) -> Self {
        WeightFile::Sharded(file)
    }
}

/// Progress of a weight load (runtime.md §2 step 8), given to the callback of [`LoadOptions`]
/// after each param, in declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadProgress<'a> {
    /// The param just loaded (or skipped: a declared but unused param counts with 0 bytes).
    pub param: &'a str,
    /// Its index in declaration order.
    pub index: usize,
    /// The number of declared params.
    pub count: usize,
    /// Bytes uploaded so far, this param included (the upload sizes of runtime.md §2 step 4).
    pub bytes_done: u64,
    /// Bytes of the whole load.
    pub bytes_total: u64,
}

/// Options of a weight load (runtime.md §2 step 8). The default has no callback and no token:
/// the load of M1.
#[derive(Default)]
pub struct LoadOptions<'a> {
    /// Called after each param, in declaration order, never concurrently.
    pub progress: Option<&'a mut dyn FnMut(&LoadProgress<'_>)>,
    /// Checked before each param; a set token stops the load with
    /// [`RuntimeError::LoadCancelled`], freeing every tensor uploaded so far.
    pub cancel: Option<&'a CancellationToken>,
}

impl fmt::Debug for LoadOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadOptions")
            .field("progress", &self.progress.is_some())
            .field("cancel", &self.cancel)
            .finish()
    }
}

/// A loaded param: in the compute dtype, or quantized blocks for the `weight` of `nn.linear` and
/// `nn.embedding` (graph-ir.md §2.2).
#[derive(Debug, Clone)]
pub(crate) enum ParamValue {
    /// Boxed: a `DynTensor` is a few hundred bytes.
    Float(Box<DynTensor>),
    /// Shared: one quantized tensor for every use (tied params).
    Quant(Arc<QTensor>),
}

/// The params of a model, and the checked `freq_factors` values (runtime.md §2 step 7).
#[derive(Debug, Default)]
pub(crate) struct Loaded {
    pub params: HashMap<String, ParamValue>,
    pub freq_factors: HashMap<String, Vec<f32>>,
}

fn weight_error(tensor: &str, problem: WeightProblem) -> RuntimeError {
    RuntimeError::Weight {
        tensor: tensor.to_owned(),
        problem,
    }
}

fn size_error(tensor: &str, reason: String) -> RuntimeError {
    weight_error(tensor, WeightProblem::Size { reason })
}

// ---------------------------------------------------------------------------------------------
// Uses of the params in the plan.

/// How the nodes use one param, after expanding repeats (graph-ir.md §2.6).
#[derive(Debug, Default, Clone)]
struct Uses {
    /// At least one node uses it.
    used: bool,
    /// Every use is the `weight` of `nn.linear` or `nn.embedding`, so quantized blocks can stay
    /// quantized (graph-ir.md §2.2).
    quant_ok: bool,
    /// A node path using it as `freq_factors` of `transformer.rope` (graph-ir.md §3.4.1).
    freq_factors: Option<String>,
}

/// The uses of every declared param, expanded (graph-ir.md §2.6). A prefix without `{i}` is the
/// same in every iteration and is walked once.
fn param_uses(plan: &Plan) -> Result<HashMap<String, Uses>> {
    fn walk(block: &Block, prefix: &str, path: &str, out: &mut HashMap<String, Uses>) {
        for step in &block.steps {
            match &step.kind {
                StepKind::Op(op) => {
                    for (k, name) in op.params.iter().enumerate() {
                        let Some(name) = name else { continue };
                        let role = op.op.params.get(k).map_or("", |p| p.name);
                        let quant =
                            matches!(op.op.name, "nn.linear" | "nn.embedding") && role == "weight";
                        let entry = out.entry(format!("{prefix}{name}")).or_insert(Uses {
                            used: false,
                            quant_ok: true,
                            freq_factors: None,
                        });
                        entry.used = true;
                        entry.quant_ok &= quant;
                        if op.op.name == "transformer.rope" && role == "freq_factors" {
                            entry
                                .freq_factors
                                .get_or_insert_with(|| format!("{path}{}", step.id));
                        }
                    }
                }
                StepKind::Repeat(r) => {
                    let iterations = if r.params_prefix.contains("{i}") {
                        r.count
                    } else {
                        r.count.min(1)
                    };
                    for i in 0..iterations {
                        let inner = format!("{prefix}{}", expand_prefix(&r.params_prefix, i));
                        let inner_path = format!("{path}{}[{i}]/", step.id);
                        walk(&r.body, &inner, &inner_path, out);
                    }
                }
            }
        }
    }
    let mut out = HashMap::new();
    walk(&plan.program.root, "", "", &mut out);
    let declared: HashSet<&str> = plan.params.iter().map(|(n, _)| n.as_str()).collect();
    if let Some(missing) = out.keys().find(|n| !declared.contains(n.as_str())) {
        return Err(RuntimeError::internal(format!(
            "a node uses param `{missing}`, which the graph doesn't declare, after validation"
        )));
    }
    Ok(out)
}

/// The params used as `freq_factors` of `transformer.rope`, in declaration order, with a node
/// path using each.
pub(crate) fn freq_factor_params(plan: &Plan) -> Result<Vec<(String, String)>> {
    let uses = param_uses(plan)?;
    Ok(plan
        .params
        .iter()
        .filter_map(|(name, _)| {
            let node = uses.get(name)?.freq_factors.clone()?;
            Some((name.clone(), node))
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------
// Sources: what the checks and the uploads see of one param.

/// The stored element type of a param that passed step 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// `F32`, `F16` or `BF16`.
    Float(DType),
    /// GGUF blocks: a native format or a fallback type.
    Blocks(BlockType),
}

/// Where a param's bytes are.
enum Bytes<'s> {
    /// A tensor of a safetensors file or checkpoint, by name.
    File(&'s WeightFile, &'s str),
    /// A byte range of a tensor of one safetensors file of a weight map (relative to the
    /// tensor's data).
    Shard(&'s SafetensorsFile, &'s str, Range<usize>),
    /// A byte range of a tensor of a GGUF file of a weight map (relative to the tensor's data).
    Gguf(&'s Arc<GgufFile>, &'s str, Range<usize>),
    /// No bytes: the unit tests of the step 4 checks, which never read data.
    #[cfg(test)]
    None,
}

impl Bytes<'_> {
    fn read(&self, param: &str) -> Result<&[u8]> {
        let out_of_range = |len: usize, range: &Range<usize>| {
            size_error(
                param,
                format!("its byte range {range:?} lies outside the tensor's {len} bytes"),
            )
        };
        match self {
            Bytes::File(file, name) => file.data(name),
            Bytes::Shard(file, name, range) => {
                let data = file
                    .tensor(name)
                    .map_err(|source| RuntimeError::WeightFile { source })?
                    .data();
                data.get(range.clone())
                    .ok_or_else(|| out_of_range(data.len(), range))
            }
            Bytes::Gguf(file, name, range) => {
                let data = file
                    .tensor(name)
                    .map_err(|source| RuntimeError::GgufFile { source })?
                    .data();
                data.get(range.clone())
                    .ok_or_else(|| out_of_range(data.len(), range))
            }
            #[cfg(test)]
            Bytes::None => Err(RuntimeError::internal("no bytes")),
        }
    }
}

/// One param after the checks of steps 1–3.
struct Entry<'s> {
    name: &'s str,
    storage: Storage,
    /// The stored shape (after the map's leading views), graph order.
    shape: Vec<usize>,
    /// The map's host transform (empty for a safetensors source).
    transform: &'s [ResolvedTransform],
    bytes: Bytes<'s>,
    /// The length of the byte range (checked against the stored size in step 4).
    range_len: u64,
}

/// What step 5 does with a param.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// Declared but unused: checked, not uploaded.
    Unused,
    /// Kept as blocks of a native format.
    Quant(QuantFormat),
    /// `f32` values on the host (dequantized, widened, transformed), uploaded, cast once.
    Values,
    /// The stored float bytes, uploaded as stored (or widened) and cast once.
    Direct,
}

/// One param after step 4.
struct Prepared<'s> {
    entry: Entry<'s>,
    form: Form,
    /// The upload size of step 4 (0 for an unused param).
    upload_bytes: u64,
    freq_factors: Option<String>,
}

/// The device's largest buffer (`usize::MAX` on the CPU).
fn device_limit(plan: &Plan) -> Result<usize> {
    kernel_access::max_buffer_bytes(plan.device()).map_err(|source| {
        RuntimeError::DeviceUnavailable {
            device: plan.device().to_string(),
            source,
        }
    })
}

/// Loads the params of `plan` from a safetensors file (runtime.md §2). Without a file, every
/// declared param is missing.
pub(crate) fn load_file(
    plan: &Plan,
    file: Option<&WeightFile>,
    options: &mut LoadOptions<'_>,
) -> Result<Loaded> {
    // Step 1: strict match.
    for (name, _) in &plan.params {
        if file.and_then(|f| f.info(name)).is_none() {
            return Err(weight_error(name, WeightProblem::Missing));
        }
    }
    let Some(file) = file else {
        return load_entries(plan, Vec::new(), options);
    };
    let declared: HashSet<&str> = plan.params.iter().map(|(n, _)| n.as_str()).collect();
    let mut extra: Vec<&str> = file
        .names()
        .into_iter()
        .filter(|n| !declared.contains(n))
        .collect();
    extra.sort_unstable();
    if let Some(name) = extra.first() {
        return Err(weight_error(name, WeightProblem::Extra));
    }
    // Steps 2–3.
    let mut entries = Vec::with_capacity(plan.params.len());
    for (name, declared) in &plan.params {
        let Some(info) = file.info(name) else {
            return Err(weight_error(name, WeightProblem::Missing));
        };
        let storage = safetensors_storage(name, info.dtype())?;
        check_shape(name, declared, info.shape(), &[])?;
        let (start, end) = info.data_offsets();
        let range_len = end.checked_sub(start).ok_or_else(|| {
            size_error(name, format!("its byte range {start}..{end} is reversed"))
        })?;
        if info.byte_len() != range_len {
            return Err(size_error(
                name,
                format!("its byte range {start}..{end} doesn't hold its data"),
            ));
        }
        entries.push(Entry {
            name,
            storage,
            shape: info.shape().to_vec(),
            transform: &[],
            bytes: Bytes::File(file, name),
            range_len: range_len as u64,
        });
    }
    load_entries(plan, entries, options)
}

/// Step 2 for a safetensors dtype.
fn safetensors_storage(name: &str, dtype: SafetensorsDtype) -> Result<Storage> {
    match dtype {
        SafetensorsDtype::F32 => Ok(Storage::Float(DType::F32)),
        SafetensorsDtype::F16 => Ok(Storage::Float(DType::F16)),
        SafetensorsDtype::BF16 => Ok(Storage::Float(DType::BF16)),
        SafetensorsDtype::F64
        | SafetensorsDtype::F8E5M2
        | SafetensorsDtype::F8E4M3
        | SafetensorsDtype::F8E4M3Fnuz
        | SafetensorsDtype::F8E5M2Fnuz
        | SafetensorsDtype::F8E8M0
        | SafetensorsDtype::F6E2M3
        | SafetensorsDtype::F6E3M2
        | SafetensorsDtype::F4 => Err(weight_error(
            name,
            WeightProblem::UnsupportedStorage {
                stored: dtype.name().to_owned(),
            },
        )),
        _ => Err(weight_error(
            name,
            WeightProblem::NotFloat {
                stored: dtype.name().to_owned(),
            },
        )),
    }
}

/// Step 2 for a weight map's storage dtype (graph-ir.md §2.2, formats.md §2.2).
fn map_storage(name: &str, dtype: StorageDtype) -> Result<Storage> {
    let unsupported = || {
        weight_error(
            name,
            WeightProblem::UnsupportedStorage {
                stored: dtype.name().to_ascii_uppercase(),
            },
        )
    };
    match dtype.class() {
        WeightClass::Float => match dtype {
            StorageDtype::F32 => Ok(Storage::Float(DType::F32)),
            StorageDtype::F16 => Ok(Storage::Float(DType::F16)),
            StorageDtype::Bf16 => Ok(Storage::Float(DType::BF16)),
            _ => Err(unsupported()),
        },
        WeightClass::Native | WeightClass::Fallback => match dtype {
            StorageDtype::Ggml(t) => BlockType::from_ggml_id(t.id())
                .map(Storage::Blocks)
                .ok_or_else(unsupported),
            _ => Err(unsupported()),
        },
        WeightClass::NonFloat => Err(weight_error(
            name,
            WeightProblem::NotFloat {
                stored: dtype.name().to_ascii_uppercase(),
            },
        )),
        WeightClass::Unsupported => Err(unsupported()),
    }
}

/// Step 3: the shape after the host transform equals the declared shape.
fn check_shape(
    name: &str,
    declared: &[usize],
    stored: &[usize],
    transform: &[ResolvedTransform],
) -> Result<()> {
    let mut shape: Vec<u64> = stored.iter().map(|&d| d as u64).collect();
    for t in transform {
        shape = t
            .output_shape(&shape)
            .map_err(|reason| RuntimeError::HostTransform {
                tensor: name.to_owned(),
                reason,
            })?;
    }
    let matches =
        shape.len() == declared.len() && shape.iter().zip(declared).all(|(&s, &d)| s == d as u64);
    if !matches {
        return Err(weight_error(
            name,
            WeightProblem::Shape {
                declared: declared.to_vec(),
                stored: shape
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(usize::MAX))
                    .collect(),
            },
        ));
    }
    Ok(())
}

/// A file of a weight map, opened once and shared by its entries.
enum MapFile {
    Gguf(Arc<GgufFile>),
    /// The file and the absolute start of its data section (`8 + header length`).
    Safetensors(SafetensorsFile, u64),
}

/// Opens a file of a weight map: GGUF if it starts with `GGUF`, else one safetensors file. A file
/// that can't be read is opened as GGUF, whose reader reports the `Io` error with the path.
fn open_map_file(path: &Path) -> Result<MapFile> {
    let mut head = [0u8; 8];
    let sniffed = File::open(path).and_then(|mut f| {
        let mut read = 0;
        while read < head.len() {
            match f.read(&mut head[read..]) {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(read)
    });
    let gguf = match sniffed {
        Ok(read) => read >= 4 && &head[..4] == b"GGUF",
        Err(_) => true,
    };
    if gguf {
        return GgufFile::open(path)
            .map(|f| MapFile::Gguf(Arc::new(f)))
            .map_err(|source| RuntimeError::GgufFile { source });
    }
    let file = SafetensorsFile::open(path).map_err(|source| RuntimeError::WeightFile { source })?;
    // The reader validated the 8-byte header length against the file's size.
    let start = 8u64.saturating_add(u64::from_le_bytes(head));
    Ok(MapFile::Safetensors(file, start))
}

/// The GGUF type a storage dtype names.
fn ggml_type_of(dtype: StorageDtype) -> Option<GgmlType> {
    match dtype {
        StorageDtype::F32 => Some(GgmlType::F32),
        StorageDtype::F16 => Some(GgmlType::F16),
        StorageDtype::Bf16 => Some(GgmlType::BF16),
        StorageDtype::Ggml(t) => Some(t),
        StorageDtype::Safetensors(_) => None,
    }
}

/// The safetensors dtype a storage dtype names.
fn safetensors_dtype_of(dtype: StorageDtype) -> Option<SafetensorsDtype> {
    match dtype {
        StorageDtype::F32 => Some(SafetensorsDtype::F32),
        StorageDtype::F16 => Some(SafetensorsDtype::F16),
        StorageDtype::Bf16 => Some(SafetensorsDtype::BF16),
        StorageDtype::Safetensors(d) => Some(d),
        StorageDtype::Ggml(_) => None,
    }
}

/// Loads the params of `plan` from a resolved weight map (runtime.md §2, polyp-format.md §10.7).
pub(crate) fn load_map(
    plan: &Plan,
    map: &ResolvedWeightMap,
    options: &mut LoadOptions<'_>,
) -> Result<Loaded> {
    // Step 1: strict match. A param the map gives twice is an extra entry.
    let mut by_param = HashMap::with_capacity(map.entries.len());
    let mut extra: Vec<&str> = Vec::new();
    let declared: HashSet<&str> = plan.params.iter().map(|(n, _)| n.as_str()).collect();
    for entry in &map.entries {
        if !declared.contains(entry.param.as_str())
            || by_param.insert(entry.param.as_str(), entry).is_some()
        {
            extra.push(&entry.param);
        }
    }
    for (name, _) in &plan.params {
        if !by_param.contains_key(name.as_str()) {
            return Err(weight_error(name, WeightProblem::Missing));
        }
    }
    extra.sort_unstable();
    if let Some(name) = extra.first() {
        return Err(weight_error(name, WeightProblem::Extra));
    }

    // Steps 2–3 on the map's metadata.
    let mut checked = Vec::with_capacity(plan.params.len());
    for (name, declared) in &plan.params {
        let Some(&e) = by_param.get(name.as_str()) else {
            return Err(weight_error(name, WeightProblem::Missing));
        };
        let storage = map_storage(name, e.storage_dtype)?;
        let shape = e
            .shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<std::result::Result<Vec<usize>, _>>()
            .map_err(|_| size_error(name, format!("its shape {:?} is too large", e.shape)))?;
        check_shape(name, declared, &shape, &e.host_transform)?;
        if let Storage::Blocks(bt) = storage {
            check_row_length(name, bt, &shape)?;
        }
        checked.push((name.as_str(), e, storage, shape));
    }

    // The files, each opened once (their headers are validated by their readers), and every
    // entry checked against its file's header.
    let mut files: HashMap<&PathBuf, MapFile> = HashMap::new();
    for (_, e, _, _) in &checked {
        if !files.contains_key(&e.file) {
            files.insert(&e.file, open_map_file(&e.file)?);
        }
    }
    let mut entries = Vec::with_capacity(checked.len());
    for (name, e, storage, shape) in checked {
        let Some(file) = files.get(&e.file) else {
            return Err(RuntimeError::internal(format!(
                "the file of weight `{name}` was not opened"
            )));
        };
        let not_in_file = |reason: String| {
            weight_error(
                name,
                WeightProblem::NotInFile {
                    file: e.file.display().to_string(),
                    reason,
                },
            )
        };
        let (tensor_range, dtype_ok) = match file {
            MapFile::Gguf(f) => {
                let info = f
                    .info(&e.tensor)
                    .ok_or_else(|| not_in_file(format!("it holds no tensor `{}`", e.tensor)))?;
                (
                    info.byte_range(),
                    ggml_type_of(e.storage_dtype) == Some(info.ggml_type()),
                )
            }
            MapFile::Safetensors(f, start) => {
                let info = f
                    .info(&e.tensor)
                    .ok_or_else(|| not_in_file(format!("it holds no tensor `{}`", e.tensor)))?;
                let (begin, end) = info.data_offsets();
                (
                    start.saturating_add(begin as u64)..start.saturating_add(end as u64),
                    safetensors_dtype_of(e.storage_dtype) == Some(info.dtype()),
                )
            }
        };
        if !dtype_ok {
            return Err(not_in_file(format!(
                "the map stores `{}` as {}, the file doesn't",
                e.tensor, e.storage_dtype
            )));
        }
        let range = &e.byte_range;
        if range.start > range.end
            || range.start < tensor_range.start
            || range.end > tensor_range.end
        {
            return Err(not_in_file(format!(
                "the byte range {range:?} is not inside tensor `{}`'s data {tensor_range:?}",
                e.tensor
            )));
        }
        // A view selects whole elements, and whole rows of a quantized tensor.
        let unit = match storage {
            Storage::Float(d) => d.size_bytes() as u64,
            Storage::Blocks(bt) => {
                let row_len = shape.last().copied().unwrap_or(0) as u64;
                let blocks = row_len / bt.block_size() as u64;
                blocks.saturating_mul(bt.block_bytes() as u64).max(1)
            }
        };
        let offset = range.start - tensor_range.start;
        if !offset.is_multiple_of(unit) {
            return Err(not_in_file(format!(
                "the byte range {range:?} doesn't start on an element or row of tensor `{}`",
                e.tensor
            )));
        }
        let rel = usize::try_from(offset)
            .ok()
            .zip(usize::try_from(range.end - tensor_range.start).ok())
            .map(|(a, b)| a..b)
            .ok_or_else(|| size_error(name, format!("its byte range {range:?} is too large")))?;
        let bytes = match file {
            MapFile::Gguf(f) => Bytes::Gguf(f, &e.tensor, rel),
            MapFile::Safetensors(f, _) => Bytes::Shard(f, &e.tensor, rel),
        };
        entries.push(Entry {
            name,
            storage,
            shape,
            transform: &e.host_transform,
            bytes,
            range_len: range.end - range.start,
        });
    }
    load_entries(plan, entries, options)
}

/// Step 3 for blocks: the row length is a multiple of the block size.
fn check_row_length(name: &str, bt: BlockType, shape: &[usize]) -> Result<()> {
    let row_len = shape.last().copied().unwrap_or(0);
    if row_len == 0 || !row_len.is_multiple_of(bt.block_size()) {
        return Err(weight_error(
            name,
            WeightProblem::RowLength {
                format: bt.name().to_owned(),
                row_len,
                block_size: bt.block_size(),
            },
        ));
    }
    Ok(())
}

/// Step 4 for one entry: sizes, the device's largest buffer; then the form of step 5.
fn prepare<'s>(
    plan: &Plan,
    entry: Entry<'s>,
    uses: Option<&Uses>,
    compute: DType,
    limit: usize,
) -> Result<Prepared<'s>> {
    let name = entry.name;
    let too_large = |what: &'static str, bytes: u64| {
        weight_error(
            name,
            WeightProblem::TooLarge {
                what,
                bytes,
                limit,
                device: plan.device().to_string(),
            },
        )
    };
    let overflow = || size_error(name, format!("shape {:?} is too large", entry.shape));
    let numel = entry
        .shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
        .ok_or_else(overflow)?;
    // The stored size.
    let (stored_bytes, row_bytes) = match entry.storage {
        Storage::Float(d) => (
            numel
                .checked_mul(d.size_bytes() as u64)
                .ok_or_else(overflow)?,
            0,
        ),
        Storage::Blocks(bt) => {
            let row_len = entry.shape.last().copied().unwrap_or(0) as u64;
            let rows = numel / row_len.max(1);
            let row_bytes = (row_len / bt.block_size() as u64)
                .checked_mul(bt.block_bytes() as u64)
                .ok_or_else(overflow)?;
            (rows.checked_mul(row_bytes).ok_or_else(overflow)?, row_bytes)
        }
    };
    if stored_bytes != entry.range_len {
        return Err(size_error(
            name,
            format!(
                "its byte range holds {} bytes, but {numel} elements of shape {:?} take {stored_bytes}",
                entry.range_len, entry.shape
            ),
        ));
    }
    // Host buffers of `f32` values must fit the address space.
    let f32_bytes = numel.checked_mul(4).ok_or_else(overflow)?;
    if isize::try_from(f32_bytes).is_err() || usize::try_from(stored_bytes).is_err() {
        return Err(overflow());
    }

    let Some(uses) = uses.filter(|u| u.used) else {
        return Ok(Prepared {
            entry,
            form: Form::Unused,
            upload_bytes: 0,
            freq_factors: None,
        });
    };
    let freq_factors = uses.freq_factors.clone();
    let quant = match entry.storage {
        Storage::Blocks(bt) if uses.quant_ok && entry.transform.is_empty() => bt.native(),
        _ => None,
    };
    let limit64 = limit as u64;
    if let Some(format) = quant {
        // Row chunks strictly below the largest buffer, rounded up to `i32` words (ADR-0015
        // decision 4; the chunk rule of `QTensor::upload`).
        let words_limit = (limit64.saturating_sub(1)) / 4 * 4;
        if row_bytes > words_limit {
            return Err(too_large("one row", row_bytes));
        }
        let per_chunk = words_limit / row_bytes.max(1);
        let rows = stored_bytes / row_bytes.max(1);
        let full = rows / per_chunk;
        let rest = rows % per_chunk;
        let ceil4 = |b: u64| b.div_ceil(4).checked_mul(4);
        let chunk_bytes = per_chunk
            .checked_mul(row_bytes)
            .and_then(ceil4)
            .ok_or_else(overflow)?;
        let rest_bytes = rest
            .checked_mul(row_bytes)
            .and_then(ceil4)
            .ok_or_else(overflow)?;
        let upload_bytes = full
            .checked_mul(chunk_bytes)
            .and_then(|b| b.checked_add(rest_bytes))
            .ok_or_else(overflow)?;
        return Ok(Prepared {
            entry,
            form: Form::Quant(format),
            upload_bytes,
            freq_factors,
        });
    }
    // A float param, or a dequantized one: in the compute dtype (`f32` for `freq_factors`,
    // which the op reads as `f32` values, graph-ir.md §3.4.1).
    let target = if freq_factors.is_some() {
        DType::F32
    } else {
        compute
    };
    let upload_bytes = numel
        .checked_mul(target.size_bytes() as u64)
        .ok_or_else(overflow)?;
    if upload_bytes >= limit64 {
        return Err(too_large("the tensor", upload_bytes));
    }
    let form = match entry.storage {
        Storage::Float(_) if entry.transform.is_empty() && freq_factors.is_none() => Form::Direct,
        _ => Form::Values,
    };
    // An upload that goes through `f32` on the device (widened or dequantized values, cast
    // there) allocates that `f32` tensor too.
    let staged = match (form, entry.storage) {
        (Form::Direct, Storage::Float(stored)) => stored != target && target != DType::F32,
        _ => target != DType::F32,
    };
    if staged && f32_bytes >= limit64 {
        return Err(too_large("its f32 staging tensor", f32_bytes));
    }
    Ok(Prepared {
        entry,
        form,
        upload_bytes,
        freq_factors,
    })
}

/// Steps 4–8 for checked entries in declaration order.
fn load_entries(
    plan: &Plan,
    entries: Vec<Entry<'_>>,
    options: &mut LoadOptions<'_>,
) -> Result<Loaded> {
    let uses = param_uses(plan)?;
    let compute = to_backend_dtype(plan.compute_dtype().dtype());
    let limit = device_limit(plan)?;
    // Step 4 for every tensor before any data is read.
    let mut prepared = Vec::with_capacity(entries.len());
    let mut total: u64 = 0;
    for entry in entries {
        let entry_uses = uses.get(entry.name);
        let p = prepare(plan, entry, entry_uses, compute, limit)?;
        total = total.saturating_add(p.upload_bytes);
        prepared.push(p);
    }

    let count = prepared.len();
    let mut loaded = Loaded::default();
    let mut done: u64 = 0;
    for (index, p) in prepared.into_iter().enumerate() {
        let name = p.entry.name;
        if options.cancel.is_some_and(CancellationToken::is_cancelled) {
            // `loaded` is dropped here: every tensor uploaded so far is freed.
            return Err(RuntimeError::LoadCancelled {
                before: name.to_owned(),
            });
        }
        match p.form {
            Form::Unused => {
                tracing::debug!(param = %name, "param is declared but unused; not uploaded");
            }
            Form::Quant(format) => {
                let q = upload_quant(plan, &p.entry, format)?;
                if let QStorage::Device(chunks) = q.storage() {
                    let words: Vec<&DynTensor> = chunks.iter().map(QChunk::words).collect();
                    check_upload(name, &words)?;
                }
                loaded
                    .params
                    .insert(name.to_owned(), ParamValue::Quant(Arc::new(q)));
            }
            Form::Direct => {
                let data = p.entry.bytes.read(name)?;
                let Storage::Float(stored) = p.entry.storage else {
                    return Err(RuntimeError::internal(format!(
                        "weight `{name}`: a direct upload of blocks"
                    )));
                };
                let t = upload_float(plan, name, &p.entry.shape, stored, data, compute)?;
                check_upload(name, &[&t])?;
                loaded
                    .params
                    .insert(name.to_owned(), ParamValue::Float(Box::new(t)));
            }
            Form::Values => {
                let (t, factors) = upload_values(plan, &p, compute)?;
                check_upload(name, &[&t])?;
                if let Some(values) = factors {
                    loaded.freq_factors.insert(name.to_owned(), values);
                }
                loaded
                    .params
                    .insert(name.to_owned(), ParamValue::Float(Box::new(t)));
            }
        }
        done = done.saturating_add(p.upload_bytes);
        if let Some(callback) = options.progress.as_mut() {
            callback(&LoadProgress {
                param: name,
                index,
                count,
                bytes_done: done,
                bytes_total: total,
            });
        }
    }
    tracing::debug!(
        params = loaded.params.len(),
        device = %plan.device(),
        bytes = done,
        "loaded weights"
    );
    Ok(loaded)
}

/// Step 9: the device has written param `name`'s buffers (`tensors`, its upload): one device
/// sync that returns an error CubeCL deferred, such as a failed allocation (M3-4), as
/// [`RuntimeError::WeightUpload`] naming the param. A no-op on the CPU.
fn check_upload(name: &str, tensors: &[&DynTensor]) -> Result<()> {
    DynTensor::check_buffers(tensors).map_err(|source| RuntimeError::WeightUpload {
        tensor: name.to_owned(),
        source,
    })
}

/// A tensor's bytes in a GGUF file, shared with the file (no copy): host storage of a quantized
/// param on the CPU (quantization.md §3).
struct GgufTensorBytes {
    file: Arc<GgufFile>,
    tensor: String,
}

impl AsRef<[u8]> for GgufTensorBytes {
    fn as_ref(&self) -> &[u8] {
        // The tensor was found when the map was checked; an empty slice would fail
        // `HostBlocks`'s range check, never index out of bounds.
        self.file
            .tensor(&self.tensor)
            .map(|view| view.data())
            .unwrap_or(&[])
    }
}

/// Step 5, a quantized param kept quantized: on the CPU the file's blocks in place; on a GPU row
/// chunks of `i32` words in CubeCL's persistent pool (ADR-0015 decisions 1, 4, 5).
fn upload_quant(plan: &Plan, entry: &Entry<'_>, format: QuantFormat) -> Result<QTensor> {
    let name = entry.name;
    let quant_error = |source| RuntimeError::WeightQuant {
        tensor: name.to_owned(),
        source,
    };
    let blocks = match &entry.bytes {
        Bytes::Gguf(file, tensor, range) => HostBlocks::Shared {
            buffer: Arc::new(GgufTensorBytes {
                file: Arc::clone(file),
                tensor: (*tensor).to_owned(),
            }),
            range: range.clone(),
        },
        other => HostBlocks::Owned(copy(name, other.read(name)?)?),
    };
    let host = QTensor::from_host(format, entry.shape.clone(), blocks).map_err(quant_error)?;
    if plan.device() == DeviceId::Cpu {
        Ok(host)
    } else {
        host.upload(plan.device()).map_err(quant_error)
    }
}

/// Step 5 for float bytes without a host transform: uploaded as stored (or widened to `f32` on
/// the host, exactly) and cast once to the compute dtype on the device.
fn upload_float(
    plan: &Plan,
    name: &str,
    shape: &[usize],
    stored: DType,
    data: &[u8],
    compute: DType,
) -> Result<DynTensor> {
    let (dtype, bytes) = if stored == compute || stored == DType::F32 {
        (stored, copy(name, data)?)
    } else {
        // F16/BF16 stored, another compute dtype: widen to f32 on the host (exact).
        let widen: fn(u16) -> f32 = if stored == DType::F16 {
            f16_to_f32
        } else {
            bf16_to_f32
        };
        let len = data.len() / 2 * 4;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| weight_error(name, WeightProblem::Allocation { bytes: len }))?;
        let (chunks, _) = data.as_chunks::<2>();
        for &pair in chunks {
            out.extend_from_slice(&widen(u16::from_le_bytes(pair)).to_le_bytes());
        }
        (DType::F32, out)
    };
    upload_bytes(plan, name, shape, dtype, bytes, compute)
}

/// Uploads `bytes` of `dtype` and casts them to `target` on the device.
fn upload_bytes(
    plan: &Plan,
    name: &str,
    shape: &[usize],
    dtype: DType,
    bytes: Vec<u8>,
    target: DType,
) -> Result<DynTensor> {
    let shape = shape.iter().map(|&d| d as u64).collect();
    let upload_error = |source| RuntimeError::WeightUpload {
        tensor: name.to_owned(),
        source,
    };
    let host = TensorData::new(dtype, shape, bytes).map_err(upload_error)?;
    let tensor = DynTensor::from_data(&host, plan.device()).map_err(upload_error)?;
    if dtype == target {
        Ok(tensor)
    } else {
        tensor.cast(target).map_err(upload_error)
    }
}

/// Step 5 through `f32` host values: blocks dequantized with the format's reference formula
/// (quantization.md §2, §6), or float bytes widened exactly; then the host transform; then, for
/// `freq_factors`, the check of step 7; then one upload and one cast.
fn upload_values(
    plan: &Plan,
    p: &Prepared<'_>,
    compute: DType,
) -> Result<(DynTensor, Option<Vec<f32>>)> {
    let entry = &p.entry;
    let name = entry.name;
    let data = entry.bytes.read(name)?;
    let values = match entry.storage {
        Storage::Blocks(bt) => {
            let values = dequantize_host(bt, data, &entry.shape).map_err(|source| {
                RuntimeError::WeightQuant {
                    tensor: name.to_owned(),
                    source,
                }
            })?;
            tracing::warn!(
                tensor = %name,
                format = bt.name(),
                stored_bytes = data.len(),
                extra_bytes = (values.len() as u64).saturating_mul(compute.size_bytes() as u64),
                "dequantized when loading (another use, a host transform or a fallback type): \
                 it takes extra memory"
            );
            values
        }
        Storage::Float(stored) => widen_to_f32(name, stored, data)?,
    };
    let (values, shape) = if entry.transform.is_empty() {
        (values, entry.shape.clone())
    } else {
        let shape: Vec<u64> = entry.shape.iter().map(|&d| d as u64).collect();
        let values_len = values.len();
        let (values, shape) =
            apply_host_transform(entry.transform, values, shape).map_err(|reason| {
                if reason.starts_with(HOST_TRANSFORM_ALLOCATION_FAILED) {
                    // An output buffer couldn't be reserved: `OutOfMemory` (runtime.md §5).
                    weight_error(
                        name,
                        WeightProblem::Allocation {
                            bytes: values_len.saturating_mul(4),
                        },
                    )
                } else {
                    RuntimeError::HostTransform {
                        tensor: name.to_owned(),
                        reason,
                    }
                }
            })?;
        let shape = shape
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<usize>, _>>()
            .map_err(|_| size_error(name, "its transformed shape is too large".into()))?;
        (values, shape)
    };
    let factors = match &p.freq_factors {
        Some(node) => Some(check_freq_factors(name, node, &values)?),
        None => None,
    };
    let target = if factors.is_some() {
        DType::F32
    } else {
        compute
    };
    let len = values.len().saturating_mul(4);
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| weight_error(name, WeightProblem::Allocation { bytes: len }))?;
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    drop(values);
    let t = upload_bytes(plan, name, &shape, DType::F32, bytes, target)?;
    Ok((t, factors))
}

/// Runtime.md §2 step 7: the `f32` values of a `freq_factors` param, read through
/// `DynTensor::read_freq_factors` (every value finite and `> 0`, else `InvalidValue` naming the
/// first bad index) on the host, before the param is uploaded.
pub(crate) fn check_freq_factors(param: &str, node: &str, values: &[f32]) -> Result<Vec<f32>> {
    let fail = |source| RuntimeError::FreqFactors {
        param: param.to_owned(),
        node: node.to_owned(),
        source: Box::new(source),
    };
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(values.len().saturating_mul(4))
        .map_err(|_| {
            weight_error(
                param,
                WeightProblem::Allocation {
                    bytes: values.len().saturating_mul(4),
                },
            )
        })?;
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let data = TensorData::new(DType::F32, vec![values.len() as u64], bytes).map_err(fail)?;
    let host = DynTensor::from_data(&data, DeviceId::Cpu).map_err(fail)?;
    host.read_freq_factors().map_err(fail)
}

fn widen_to_f32(name: &str, stored: DType, data: &[u8]) -> Result<Vec<f32>> {
    let size = stored.size_bytes();
    let count = data.len() / size.max(1);
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| {
        weight_error(
            name,
            WeightProblem::Allocation {
                bytes: count.saturating_mul(4),
            },
        )
    })?;
    match stored {
        DType::F32 => out.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b)),
        ),
        DType::F16 => out.extend(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes(*b))),
        ),
        DType::BF16 => out.extend(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes(*b))),
        ),
        other => {
            return Err(RuntimeError::internal(format!(
                "weight `{name}`: widening {other} values"
            )));
        }
    }
    Ok(out)
}

fn copy(name: &str, data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(data.len())
        .map_err(|_| weight_error(name, WeightProblem::Allocation { bytes: data.len() }))?;
    out.extend_from_slice(data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use polypous_ir::{ComputeDtype, Graph};

    use super::*;
    use crate::PlanOptions;

    /// `fc = linear(x, w)`, `n = rms_norm(x, g)` with `w` `[2, 32]` and `g` `[32]`.
    fn plan(compute: ComputeDtype) -> Plan {
        let graph = Graph::from_json(
            br#"{
              "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
              "inputs": [ { "name": "x", "dtype": "float", "shape": [1, 32] } ],
              "outputs": [ { "name": "y", "value": "fc" }, { "name": "z", "value": "n" } ],
              "params": [
                { "name": "w", "dtype": "float", "shape": [2, 32] },
                { "name": "g", "dtype": "float", "shape": [32] }
              ],
              "nodes": [
                { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "w" } },
                { "id": "n", "op": "nn.rms_norm", "inputs": { "x": "x" }, "params": { "weight": "g" },
                  "attrs": { "eps": 1e-6 } }
              ]
            }"#,
        )
        .expect("valid graph");
        Plan::new(
            &graph,
            PlanOptions {
                device: DeviceId::Cpu,
                compute_dtype: compute,
            },
        )
        .expect("plan")
    }

    fn entry(name: &'static str, storage: Storage, shape: Vec<usize>, len: u64) -> Entry<'static> {
        Entry {
            name,
            storage,
            shape,
            transform: &[],
            bytes: Bytes::None,
            range_len: len,
        }
    }

    fn prepared(plan: &Plan, e: Entry<'static>, limit: usize) -> Result<(Form, u64)> {
        let uses = param_uses(plan)?;
        let compute = to_backend_dtype(plan.compute_dtype().dtype());
        let u = uses.get(e.name);
        prepare(plan, e, u, compute, limit).map(|p| (p.form, p.upload_bytes))
    }

    fn too_large(err: &RuntimeError) -> (&'static str, u64, usize) {
        match err {
            RuntimeError::Weight {
                problem:
                    WeightProblem::TooLarge {
                        what, bytes, limit, ..
                    },
                ..
            } => (*what, *bytes, *limit),
            other => panic!("expected WeightTooLarge, got {other:?}"),
        }
    }

    /// runtime.md §2 step 4: a quantized row chunk (rounded up to `i32` words) strictly below the
    /// device's largest buffer. A `Q8_0` row of 32 values is 34 bytes, 36 as words: a limit of
    /// 37 holds one row per chunk, 36 holds none.
    #[test]
    fn quantized_rows_at_and_past_the_largest_buffer() {
        let plan = plan(ComputeDtype::F32);
        let q = || entry("w", Storage::Blocks(BlockType::Q8_0), vec![2, 32], 68);
        assert_eq!(
            prepared(&plan, q(), 37).unwrap(),
            (Form::Quant(QuantFormat::Q8_0), 72)
        );
        // Both rows in one chunk: 68 bytes, 68 as words, below 69.
        assert_eq!(prepared(&plan, q(), 73).unwrap().1, 68);
        let err = prepared(&plan, q(), 36).unwrap_err();
        assert_eq!(too_large(&err), ("one row", 34, 36));
        assert_eq!(err.kind(), crate::ErrorKind::OutOfMemory);
    }

    /// A float tensor (or a dequantized one) must itself be strictly below the limit: `[2, 32]`
    /// `f32` is 256 bytes.
    #[test]
    fn float_tensors_at_and_past_the_largest_buffer() {
        let plan = plan(ComputeDtype::F32);
        let f = || entry("w", Storage::Float(DType::F32), vec![2, 32], 256);
        assert_eq!(prepared(&plan, f(), 257).unwrap(), (Form::Direct, 256));
        let err = prepared(&plan, f(), 256).unwrap_err();
        assert_eq!(too_large(&err), ("the tensor", 256, 256));
        // A fallback type is dequantized: the f32 tensor counts, not the blocks.
        let d = || entry("w", Storage::Blocks(BlockType::Q4_0), vec![2, 32], 36);
        assert_eq!(prepared(&plan, d(), 257).unwrap(), (Form::Values, 256));
        assert_eq!(too_large(&prepared(&plan, d(), 256).unwrap_err()).1, 256);
        // Another use of a native format (rms_norm's weight): dequantized too.
        let g = || entry("g", Storage::Blocks(BlockType::Q8_0), vec![32], 34);
        assert_eq!(prepared(&plan, g(), 129).unwrap(), (Form::Values, 128));
    }

    /// With an `f16` compute dtype, a `BF16` tensor is widened to `f32`, uploaded and cast on the
    /// device: the `f32` tensor must fit too. An `F16` one is uploaded as stored.
    #[test]
    fn staging_tensors_at_and_past_the_largest_buffer() {
        let plan = plan(ComputeDtype::F16);
        let bf16 = || entry("w", Storage::Float(DType::BF16), vec![2, 32], 128);
        assert_eq!(prepared(&plan, bf16(), 257).unwrap(), (Form::Direct, 128));
        let err = prepared(&plan, bf16(), 256).unwrap_err();
        assert_eq!(too_large(&err), ("its f32 staging tensor", 256, 256));
        let f16 = || entry("w", Storage::Float(DType::F16), vec![2, 32], 128);
        assert_eq!(prepared(&plan, f16(), 129).unwrap(), (Form::Direct, 128));
        assert_eq!(too_large(&prepared(&plan, f16(), 128).unwrap_err()).1, 128);
        // Dequantized values go through f32 on the device.
        let d = || entry("w", Storage::Blocks(BlockType::Q4_0), vec![2, 32], 36);
        assert_eq!(prepared(&plan, d(), 257).unwrap(), (Form::Values, 128));
        let err = prepared(&plan, d(), 256).unwrap_err();
        assert_eq!(too_large(&err), ("its f32 staging tensor", 256, 256));
    }

    /// Sizes are computed with checked arithmetic and must equal the byte range's length.
    #[test]
    fn sizes_overflow_and_byte_range_lengths() {
        let plan = plan(ComputeDtype::F32);
        let size = |e| match prepared(&plan, e, usize::MAX) {
            Err(RuntimeError::Weight {
                problem: WeightProblem::Size { reason },
                ..
            }) => reason,
            other => panic!("expected a size error, got {other:?}"),
        };
        let huge = 1usize << 40;
        size(entry("w", Storage::Float(DType::F32), vec![huge, huge], 0));
        size(entry(
            "w",
            Storage::Float(DType::F32),
            vec![huge, 1 << 23],
            0,
        ));
        size(entry(
            "w",
            Storage::Blocks(BlockType::Q8_0),
            vec![huge, huge],
            0,
        ));
        // One byte off either way.
        size(entry("w", Storage::Float(DType::F32), vec![2, 32], 255));
        size(entry("w", Storage::Float(DType::F32), vec![2, 32], 257));
        size(entry(
            "w",
            Storage::Blocks(BlockType::Q8_0),
            vec![2, 32],
            67,
        ));
        size(entry(
            "w",
            Storage::Blocks(BlockType::Q8_0),
            vec![2, 32],
            69,
        ));
    }

    /// runtime.md §2 step 7 through `DynTensor::read_freq_factors`: finite and `> 0`, else
    /// `InvalidInput` naming the param, the node and the first bad index.
    #[test]
    fn freq_factors_are_checked() {
        assert_eq!(
            check_freq_factors("ff", "l[0]/rope", &[1.0, 0.5, 8.0]).unwrap(),
            vec![1.0, 0.5, 8.0]
        );
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, -0.0] {
            let err = check_freq_factors("ff", "l[0]/rope", &[1.0, 2.0, bad]).unwrap_err();
            assert_eq!(err.kind(), crate::ErrorKind::InvalidInput, "{bad}: {err}");
            assert_eq!(err.node(), Some("l[0]/rope"));
            let text = err.to_string();
            assert!(text.contains("`ff`") && text.contains('2'), "{text}");
        }
    }
}
