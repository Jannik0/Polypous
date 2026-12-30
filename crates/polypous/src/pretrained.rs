//! Pretrained models with `.polyp` definitions (public-api.md §1.5): the engine's definition
//! registry ([`Engine::register_polyp`], [`Engine::register_polyp_json`], [`Engine::polyps`]) and
//! [`Engine::load`], with [`LoadOptions`], [`DefinitionRef`] and [`LoadEvent`].
//!
//! A thin layer over `polypous-polyp` (definitions, weight maps, polyp-format.md §7, §12),
//! `polypous-runtime` (plan, weights) and `polypous-pipelines` (the tokenizer and chat template a
//! load builds). A text-generation model keeps what its task needs ([`Pretrained`]); the task
//! handle (`Model::text_generation`) is built on it.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError};

use polypous_pipelines::{
    BuiltComponents, ChatTemplateOrigin, ComponentBuilder, PromptRenderer, TextGenerationConfig,
    TextPipeline, TokenizerHook,
};
use polypous_polyp::diag::{Diagnostic, Diagnostics, Severity};
use polypous_polyp::hyper::LoadValues;
use polypous_polyp::polyp::{CheckOptions, Mode, Polyp, Stage};
use polypous_polyp::registry::{Origin, RegisterError, Registry, Selection};
use polypous_polyp::source::{OpenErrorKind, OpenFailure};
use polypous_runtime::{LoadProgress, Plan, PlanOptions, RuntimeError};
use serde::{Deserialize, Serialize};

use crate::cancel::CancellationToken;
use crate::device::{self, DeviceId};
use crate::engine::{Engine, object_from_json};
use crate::error::{Error, ErrorKind, guard};
use crate::graph::Graph;
use crate::model::{
    DefinitionInfo, Model, ModelInfo, Task, cancelled, check_cancel, model_info, runtime_error,
};
use crate::polyp::{ModelSource, definition_error};
use crate::tensor::ComputeDtype;

const LOAD_PREFIX: &str = "Could not load the model: ";
const REGISTER_PREFIX: &str = "Could not register the definition: ";

// ---- the registry ----

/// Where a definition comes from. JSON: `"builtin"`, `"registered"` or `"file"` (a file given
/// with [`DefinitionRef::Path`], used without registering it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PolypOrigin {
    /// A file of `polyps/`, compiled in.
    Builtin,
    /// Registered with [`Engine::register_polyp`] or [`Engine::register_polyp_json`].
    Registered,
    /// A file given by [`LoadOptions::definition`].
    File,
}

/// A registered definition (public-api.md §1.5, `Engine::polyps`).
///
/// JSON: `{"id", "version", "name", "origin": "builtin" | "registered", "file": path or null}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypInfo {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
    /// `name`.
    pub name: String,
    /// `builtin` or `registered`.
    pub origin: PolypOrigin,
    /// The registered file; null for a built-in or a string.
    pub file: Option<PathBuf>,
}

/// A definition a registration added: `{"id", "version", "file", "replaced": version or null}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypRegistered {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
    /// The file; null for [`Engine::register_polyp_json`].
    pub file: Option<PathBuf>,
    /// The version it replaced, or null.
    pub replaced: Option<String>,
}

/// A definition a registration skipped: `{"id", "version", "file", "reason"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypSkipped {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
    /// The file; null for [`Engine::register_polyp_json`].
    pub file: Option<PathBuf>,
    /// Why it was skipped.
    pub reason: String,
}

/// What a registration did (public-api.md §1.5, polyp-format.md §7.3).
///
/// JSON: `{"registered": [PolypRegistered…], "skipped": [PolypSkipped…]}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypRegistration {
    /// Added definitions, and those that replaced a lower version.
    pub registered: Vec<PolypRegistered>,
    /// Definitions that were not registered, with the reason.
    pub skipped: Vec<PolypSkipped>,
}

impl PolypRegistration {
    /// The registration's JSON form.
    pub fn to_json(&self) -> String {
        // Strings and paths: serializing cannot fail (a non-UTF-8 path falls back).
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

impl PolypInfo {
    /// The entry's JSON form.
    pub fn to_json(&self) -> String {
        // Strings and a path: serializing cannot fail (a non-UTF-8 path falls back).
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// The built-in registry of a new engine: the files of `polyps/`, checked with the component
/// hook (their chat templates compile). A built-in that doesn't validate is a bug.
pub(crate) fn builtin_registry() -> Result<Registry, Error> {
    Registry::builtin(Some(&TokenizerHook)).map_err(|e| {
        let details = match &e {
            RegisterError::Invalid { file, diagnostics } => format!(
                "{}: {diagnostics}",
                file.as_ref()
                    .map_or("?".into(), |f| f.display().to_string())
            ),
            RegisterError::Io { path, message } => format!("{}: {message}", path.display()),
        };
        Error::new(
            ErrorKind::Internal,
            "Polypous ran into an internal error. Please report this as a bug.",
        )
        .with_details(format!("a built-in definition is invalid: {details}"))
    })
}

fn registration(r: polypous_polyp::registry::Registration) -> PolypRegistration {
    PolypRegistration {
        registered: r
            .registered
            .into_iter()
            .map(|e| PolypRegistered {
                id: e.id,
                version: e.version,
                file: e.file,
                replaced: e.replaced,
            })
            .collect(),
        skipped: r
            .skipped
            .into_iter()
            .map(|e| PolypSkipped {
                id: e.id,
                version: e.version,
                file: e.file,
                reason: e.reason,
            })
            .collect(),
    }
}

fn register_error(e: RegisterError) -> Error {
    match e {
        RegisterError::Io { path, message } => Error::new(
            ErrorKind::Io,
            format!(
                "{REGISTER_PREFIX}could not read {}: {message}.",
                path.display()
            ),
        )
        .with_details(message)
        .with_file(&path),
        RegisterError::Invalid { file, diagnostics } => {
            definition_error(REGISTER_PREFIX, &diagnostics.items, file.as_deref())
        }
    }
}

impl Engine {
    /// Registers a `.polyp` file, or every `*.polyp` file directly inside a directory (not
    /// recursive, at most 1,024), with this engine (polyp-format.md §7.3). Every file is read and
    /// validated first, its chat templates compiled; if any has an error, nothing is registered.
    /// A definition replaces a registered one with the same id only with a higher version.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Io`] if a file or the directory can't be read; [`ErrorKind::InvalidInput`]
    /// for an invalid definition (its pointer in `context.pointer`, every diagnostic in
    /// `context.details`, the file in `context.file`), a reserved id or two files that conflict.
    pub fn register_polyp(&self, path: impl AsRef<Path>) -> Result<PolypRegistration, Error> {
        let path = path.as_ref();
        guard("engine_register_polyp", || {
            let mut registry = self
                .registry()
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            registry
                .register_path_checked(path, Some(&TokenizerHook))
                .map(registration)
                .map_err(register_error)
        })
    }

    /// Registers one definition given as a string (polyp-format.md §7.3).
    ///
    /// # Errors
    ///
    /// As [`Engine::register_polyp`], without a file.
    pub fn register_polyp_json(&self, text: &str) -> Result<PolypRegistration, Error> {
        guard("engine_register_polyp", || {
            let mut registry = self
                .registry()
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            registry
                .register_json_checked(text, Some(&TokenizerHook))
                .map(registration)
                .map_err(register_error)
        })
    }

    /// The registered definitions, built-ins included, sorted by id.
    pub fn polyps(&self) -> Vec<PolypInfo> {
        let registry = self
            .registry()
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        registry
            .entries()
            .map(|e| PolypInfo {
                id: e.polyp.id().to_string(),
                version: e.polyp.version().to_string(),
                name: e.polyp.name().to_string(),
                origin: match e.origin {
                    Origin::Builtin => PolypOrigin::Builtin,
                    Origin::Registered(_) => PolypOrigin::Registered,
                },
                file: e.origin.file().map(Path::to_path_buf),
            })
            .collect()
    }
}

// ---- loading ----

/// Which definition a load uses (public-api.md §1.5). JSON: `{"id": "polypous.llama"}` (a
/// registered definition) or `{"path": "my.polyp"}` (a file, used without registering it).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum DefinitionRef {
    /// A registered definition's id.
    Id(String),
    /// A `.polyp` file.
    Path(PathBuf),
}

impl DefinitionRef {
    /// A registered definition.
    pub fn id(id: impl Into<String>) -> DefinitionRef {
        DefinitionRef::Id(id.into())
    }

    /// A `.polyp` file.
    pub fn path(path: impl AsRef<Path>) -> DefinitionRef {
        DefinitionRef::Path(path.as_ref().to_path_buf())
    }
}

/// The KV caches' dtype of a load (public-api.md §1.5, graph-ir.md §3.1.2). JSON: `"f16"`
/// (default), `"f32"`, `"bf16"` or `"compute"` (the compute dtype).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum KvCacheDtype {
    /// `f16` (the M3 default).
    #[default]
    F16,
    /// `f32`.
    F32,
    /// `bf16`.
    Bf16,
    /// The load's compute dtype.
    Compute,
}

impl KvCacheDtype {
    /// The stable name, the same as in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            KvCacheDtype::F16 => "f16",
            KvCacheDtype::F32 => "f32",
            KvCacheDtype::Bf16 => "bf16",
            KvCacheDtype::Compute => "compute",
        }
    }

    /// The dtype for a compute dtype.
    pub fn resolve(self, compute: ComputeDtype) -> ComputeDtype {
        match self {
            KvCacheDtype::F16 => ComputeDtype::F16,
            KvCacheDtype::F32 => ComputeDtype::F32,
            KvCacheDtype::Bf16 => ComputeDtype::Bf16,
            KvCacheDtype::Compute => compute,
        }
    }
}

/// Options of [`Engine::load`] (public-api.md §1.5).
///
/// JSON: an object, every field optional, unknown fields rejected: `{"device": null,
/// "compute_dtype": "f32", "kv_cache_dtype": "f16", "definition": null}`. The struct is
/// `#[non_exhaustive]`: start from `LoadOptions::default()` and set fields.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct LoadOptions {
    /// The device. `None`: the engine's primary GPU, or the CPU if there is none.
    pub device: Option<DeviceId>,
    /// The compute dtype (graph-ir.md §2.2). Default `f32`.
    pub compute_dtype: ComputeDtype,
    /// The KV caches' dtype, part of the instantiated graph (`@load.kv_cache_dtype`). Default
    /// `f16`.
    pub kv_cache_dtype: KvCacheDtype,
    /// The definition. `None`: chosen by `match` (polyp-format.md §7.2).
    pub definition: Option<DefinitionRef>,
}

impl LoadOptions {
    /// Reads options from their JSON form (public-api.md §2 rule 3).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] if `json` is not a JSON object of known fields.
    pub fn from_json(json: &str) -> Result<LoadOptions, Error> {
        guard("load_options_from_json", || {
            object_from_json(json, "The load options are not valid.")
        })
    }

    /// The options' JSON form.
    pub fn to_json(&self) -> String {
        // Plain fields; a path that is not UTF-8 can't be written: fall back to the defaults'.
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// A stage of [`Engine::load`], in order (public-api.md §1.5, polyp-format.md §12). JSON:
/// `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoadStage {
    /// §12 step 1: the GGUF header, or `config.json` and the safetensors headers.
    OpenSource,
    /// Step 2: by request or by `match`.
    SelectDefinition,
    /// Step 3: hyperparameters and checks.
    Hyperparameters,
    /// Steps 4 and 5: instantiation, the pipeline contract and its values.
    Instantiate,
    /// Step 6: the tokenizer, the chat template, the sampler.
    Components,
    /// Step 7: the resolved weight map.
    ResolveWeights,
    /// Step 8: the runtime plan for the device.
    Plan,
    /// Step 9: the weights onto the device.
    UploadWeights,
}

/// An event of [`Engine::load`] (public-api.md §1.5, §4), in this order: `stage_started` per
/// stage, `definition_selected` after `select_definition`, `warning`s at the stage that finds
/// them, `weights_progress` after each uploaded param, `loaded` last on success.
///
/// JSON: `{"event": "stage_started", "stage": "open_source"}`, `{"event":
/// "definition_selected", "id", "version", "origin", "file", "score"}`, `{"event": "warning",
/// "code", "message", "tensor"}`, `{"event": "weights_progress", "param", "tensor", "params_done",
/// "params_total", "bytes_done", "bytes_total"}`, `{"event": "loaded", "info": ModelInfo}`. Readers must accept
/// new events and fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LoadEvent {
    /// A stage begins.
    StageStarted {
        /// The stage.
        stage: LoadStage,
    },
    /// The definition was chosen (polyp-format.md §7.2).
    DefinitionSelected {
        /// `id`.
        id: String,
        /// `version`.
        version: String,
        /// `builtin`, `registered` or `file`.
        origin: PolypOrigin,
        /// The `.polyp` file, or null.
        file: Option<PathBuf>,
        /// The `match` score; null when chosen by request.
        score: Option<u64>,
    },
    /// Something the app may want to show: `unmapped_tensor`, `dequantized_weight`,
    /// `no_chat_template`, `chat_template_error`, `chat_template_fallback`, `eog_empty`,
    /// `special_token_ignored`.
    Warning {
        /// The stable code.
        code: String,
        /// A human-readable description.
        message: String,
        /// The tensor concerned, or null.
        tensor: Option<String>,
    },
    /// A param is on the device.
    WeightsProgress {
        /// The param just uploaded (or skipped as unused), as the graph names it (empty when
        /// read from JSON that has no `param`).
        #[serde(default)]
        param: String,
        /// The model file's tensor that holds it (the name a load error's `context.tensor`
        /// gives), or null.
        #[serde(default)]
        tensor: Option<String>,
        /// Params uploaded (or skipped as unused) so far.
        params_done: u64,
        /// Declared params.
        params_total: u64,
        /// Bytes uploaded so far.
        bytes_done: u64,
        /// Bytes of the whole upload.
        bytes_total: u64,
    },
    /// The model is ready.
    Loaded {
        /// What was loaded.
        info: ModelInfo,
    },
}

impl LoadEvent {
    /// The event's JSON form.
    pub fn to_json(&self) -> String {
        // Plain data: serializing cannot fail (a non-UTF-8 path falls back).
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// What a text-generation model keeps from its load for its task (pipelines.md §2): the
/// tokenizer and chat template in a [`PromptRenderer`], the definition's pipeline values
/// ([`TextGenerationConfig`]: graph input and output names, context limit and default, request
/// defaults, sampler kind) and where the template came from. `Model::text_generation` builds
/// `TextPipeline::new(model.runtime()?, renderer, config)` from it; the load has
/// already built that pipeline once, so its graph contract holds.
#[derive(Debug, Clone)]
pub(crate) struct TextParts {
    /// The tokenizer and chat template.
    pub renderer: PromptRenderer,
    /// The definition's text-generation values.
    pub config: TextGenerationConfig,
    /// `model`, `fallback` or `inline`; `None` without a template.
    pub chat_template: Option<ChatTemplateOrigin>,
}

/// What a model loaded with a definition keeps beyond its weights.
#[derive(Debug, Clone)]
pub(crate) struct Pretrained {
    /// The definition's task.
    pub task: Task,
    /// The task's parts, for `text-generation`.
    pub text: Option<TextParts>,
}

/// The error of a model source that can't be opened (public-api.md §1.5, "Errors").
fn open_error(failure: OpenFailure, path: &Path) -> Error {
    match failure {
        OpenFailure::Error(e) => {
            let kind = match e.kind {
                OpenErrorKind::Io => ErrorKind::Io,
                OpenErrorKind::Unsupported => ErrorKind::UnsupportedModel,
                OpenErrorKind::Malformed => ErrorKind::InvalidInput,
            };
            let mut error = Error::new(
                kind,
                crate::model::sentence(format!("{LOAD_PREFIX}{}", e.message)),
            )
            .with_details(e.message.clone())
            .with_file(e.file.as_deref().unwrap_or(path));
            if let Some(t) = e.tensor {
                error = error.with_tensor(t);
            }
            error
        }
        OpenFailure::Diagnostic(d) => {
            definition_error(LOAD_PREFIX, std::slice::from_ref(&d), Some(path))
        }
    }
}

fn polyp_origin(origin: &Origin, by_path: bool) -> PolypOrigin {
    match origin {
        Origin::Builtin => PolypOrigin::Builtin,
        Origin::Registered(_) if by_path => PolypOrigin::File,
        Origin::Registered(_) => PolypOrigin::Registered,
    }
}

/// Emits warning events for the diagnostics from `*from` on, and moves `*from` past them.
fn emit_warnings(
    diagnostics: &Diagnostics,
    from: &Cell<usize>,
    emit: &dyn Fn(LoadEvent) -> Result<(), Error>,
) -> Result<(), Error> {
    for d in diagnostics.items.iter().skip(from.get()) {
        if d.severity == Severity::Warning {
            emit(LoadEvent::Warning {
                code: d.code.as_str().to_string(),
                message: d.message.clone(),
                tensor: d.tensor.clone(),
            })?;
        }
    }
    from.set(diagnostics.items.len());
    Ok(())
}

/// Emits the warnings of what the components stage built (tokenizer, chat template).
fn emit_component_warnings(
    built: &BuiltComponents,
    emit: &dyn Fn(LoadEvent) -> Result<(), Error>,
) -> Result<(), Error> {
    for w in built.tokenizer.warnings() {
        emit(LoadEvent::Warning {
            code: w.code.to_string(),
            message: w.message.clone(),
            tensor: None,
        })?;
    }
    for w in &built.chat_template.warnings {
        emit(LoadEvent::Warning {
            code: w.code.to_string(),
            message: w.message.clone(),
            tensor: None,
        })?;
    }
    Ok(())
}

/// The error of a failed upload from a resolved weight map (public-api.md §1.5, "Errors"): the
/// runtime's kind (a weight stored in a type that can't be loaded is `UnsupportedModel`), and for
/// an error about one param the model file holding it in `context.file` and the file's tensor
/// name in `context.tensor` (the param is in the message).
fn upload_error(
    error: RuntimeError,
    map: Option<&polypous_polyp::weights::ResolvedWeightMap>,
) -> Error {
    let param = match &error {
        RuntimeError::LoadCancelled { .. } => return cancelled(),
        RuntimeError::Weight { tensor, .. }
        | RuntimeError::WeightUpload { tensor, .. }
        | RuntimeError::WeightQuant { tensor, .. }
        | RuntimeError::HostTransform { tensor, .. } => Some(tensor.clone()),
        RuntimeError::FreqFactors { param, .. } => Some(param.clone()),
        _ => None,
    };
    let entry = param.and_then(|p| map?.entries.iter().find(|e| e.param == p));
    let mut out = runtime_error(LOAD_PREFIX.trim_end_matches(": "), error, None);
    if let Some(e) = entry {
        // The file's tensor name replaces the param's, which the message names.
        out.context.tensor = Some(e.tensor.clone());
        out = out.with_file(&e.file);
    }
    out
}

fn internal(details: String) -> Error {
    Error::new(
        ErrorKind::Internal,
        "Polypous ran into an internal error. Please report this as a bug.",
    )
    .with_details(details)
}

impl Engine {
    /// Loads a pretrained model from a GGUF file or a Hugging Face directory with a `.polyp`
    /// definition (public-api.md §1.5, polyp-format.md §12). Blocks until the weights are on the
    /// device.
    ///
    /// Order: the device check (as [`Engine::load_graph`]), then the stages of [`LoadStage`]:
    /// open the source (headers only), choose the definition ([`LoadOptions::definition`], else
    /// `match`), hyperparameters and checks, instantiation and the pipeline contract, the
    /// components (tokenizer, chat template, sampler), the resolved weight map, the plan, and the
    /// upload. No device memory is used before `plan`. `on_event` gets the [`LoadEvent`]s in order,
    /// on the calling thread; `loaded` is the last on success. The token is checked before each
    /// stage and after each uploaded param; a cancelled load frees everything it loaded.
    ///
    /// # Errors
    ///
    /// The rows of public-api.md §1.5's error table that concern loading, with
    /// `context.operation` `engine_load` and messages `Could not load the model: …`:
    /// [`ErrorKind::BackendUnavailable`] (device), [`ErrorKind::Io`] (a model file or the `.polyp`
    /// can't be read), [`ErrorKind::UnsupportedModel`] (unknown or unsupported format, no matching
    /// definition, the model doesn't fit the definition, a weight type that can't be loaded),
    /// [`ErrorKind::InvalidInput`] (malformed files, an invalid, unknown or ambiguous definition),
    /// [`ErrorKind::UnsupportedOperation`] (a dtype the device lacks), [`ErrorKind::OutOfMemory`],
    /// [`ErrorKind::Cancelled`]. Definition diagnostics put the first error's pointer in
    /// `context.pointer`, every diagnostic in `context.details`, and in `context.file` the
    /// `.polyp` file of a registered or requested file, else the model's path.
    pub fn load(
        &self,
        source: ModelSource,
        options: LoadOptions,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(LoadEvent),
    ) -> Result<Model, Error> {
        guard("engine_load", || {
            // The engine's deadline on blocking device waits; the device is checked once it is
            // chosen (`load_inner`).
            let _deadline = polypous_backend::device::device_timeout_scope(self.device_timeout());
            self.load_inner(&source, &options, cancel, &mut on_event)
        })
    }

    fn load_inner(
        &self,
        source: &ModelSource,
        options: &LoadOptions,
        cancel: &CancellationToken,
        on_event: &mut dyn FnMut(LoadEvent),
    ) -> Result<Model, Error> {
        let on_event = RefCell::new(on_event);
        let emit = |event: LoadEvent| -> Result<(), Error> {
            // Events of one call never overlap: the callback isn't re-entered.
            let mut f = on_event.try_borrow_mut().map_err(|_| {
                internal("a load event was emitted from inside the load callback".into())
            })?;
            (*f)(event);
            Ok(())
        };
        let stage = |stage: LoadStage| -> Result<(), Error> {
            check_cancel(cancel)?;
            emit(LoadEvent::StageStarted { stage })
        };
        check_cancel(cancel)?;
        let device = self.load_device(options.device)?;
        let path = source.path.as_path();

        // Step 1.
        stage(LoadStage::OpenSource)?;
        let model_source =
            polypous_polyp::source::ModelSource::open(path, source.format.to_polyp())
                .map_err(|f| open_error(f, path))?;

        // Step 2.
        stage(LoadStage::SelectDefinition)?;
        let (selection, by_path) = self.select(&model_source, options.definition.as_ref(), path)?;
        let def_file = selection.origin.file().map(Path::to_path_buf);
        let origin = polyp_origin(&selection.origin, by_path);
        let polyp: Arc<Polyp> = selection.polyp.clone();
        emit(LoadEvent::DefinitionSelected {
            id: polyp.id().to_string(),
            version: polyp.version().to_string(),
            origin,
            file: def_file.clone(),
            score: selection.score.map(|s| s as u64),
        })?;
        let error_file = def_file.clone().unwrap_or_else(|| path.to_path_buf());

        // Steps 3–7, with a stage event and a cancellation check before each.
        let compute_dtype = options.compute_dtype;
        let kv_cache_dtype = options.kv_cache_dtype.resolve(compute_dtype);
        let load = LoadValues {
            compute_dtype: compute_dtype.as_str().to_string(),
            kv_cache_dtype: kv_cache_dtype.as_str().to_string(),
            index_dtype: "i64".to_string(),
        };
        let builder = ComponentBuilder::new();
        let warned = Cell::new(0usize);
        let built: RefCell<Option<BuiltComponents>> = RefCell::new(None);
        let failure: RefCell<Option<Error>> = RefCell::new(None);
        let on_stage = |s: Stage, diagnostics: &Diagnostics| -> bool {
            let r = (|| -> Result<(), Error> {
                emit_warnings(diagnostics, &warned, &emit)?;
                if s == Stage::ResolveWeights
                    && let Some(b) = builder.take()
                {
                    emit_component_warnings(&b, &emit)?;
                    *built.borrow_mut() = Some(b);
                }
                stage(match s {
                    Stage::Hyperparameters => LoadStage::Hyperparameters,
                    Stage::Instantiate => LoadStage::Instantiate,
                    Stage::Components => LoadStage::Components,
                    Stage::ResolveWeights => LoadStage::ResolveWeights,
                })
            })();
            match r {
                Ok(()) => true,
                Err(e) => {
                    *failure.borrow_mut() = Some(e);
                    false
                }
            }
        };
        let check = polyp.check_model(
            &model_source,
            &CheckOptions {
                load: &load,
                mode: Mode::Load,
                components: Some(&builder),
                on_stage: Some(&on_stage),
            },
        );
        if let Some(e) = failure.borrow_mut().take() {
            return Err(e);
        }
        if check.stopped {
            return Err(cancelled());
        }
        if check.diagnostics.has_errors() {
            return Err(definition_error(
                LOAD_PREFIX,
                &check.diagnostics.items,
                Some(&error_file),
            ));
        }
        emit_warnings(&check.diagnostics, &warned, &emit)?;
        let built = built.into_inner().or_else(|| builder.take());

        let pipeline = &polyp.definition().pipeline;
        let graph = check
            .graphs
            .iter()
            .find(|g| g.name == pipeline.graph)
            .ok_or_else(|| internal(format!("no instantiated graph `{}`", pipeline.graph)))?;
        let map = check.weight_maps.iter().find(|m| m.graph == graph.name);

        // Step 8.
        stage(LoadStage::Plan)?;
        let plan_options = PlanOptions {
            device: device::to_backend_id(device),
            compute_dtype: compute_dtype.to_ir(),
        };
        let plan = Plan::new(&graph.graph, plan_options)
            .map_err(|e| runtime_error(LOAD_PREFIX.trim_end_matches(": "), e, None))?;

        // Step 9.
        stage(LoadStage::UploadWeights)?;
        let progress_error: RefCell<Option<Error>> = RefCell::new(None);
        let mut progress = |p: &LoadProgress<'_>| {
            if progress_error.borrow().is_some() {
                return;
            }
            let tensor = map
                .and_then(|m| m.entries.iter().find(|e| e.param == p.param))
                .map(|e| e.tensor.clone());
            if let Err(e) = emit(LoadEvent::WeightsProgress {
                param: p.param.to_owned(),
                tensor,
                params_done: p.index as u64 + 1,
                params_total: p.count as u64,
                bytes_done: p.bytes_done,
                bytes_total: p.bytes_total,
            }) {
                *progress_error.borrow_mut() = Some(e);
            }
        };
        let runtime_model = match map {
            Some(map) => {
                let mut load_options = polypous_runtime::LoadOptions {
                    progress: Some(&mut progress),
                    cancel: Some(cancel.runtime()),
                };
                polypous_runtime::Model::from_weight_map(plan, map, &mut load_options)
            }
            None => polypous_runtime::Model::without_weights(plan),
        }
        .map_err(|e| upload_error(e, map))?;
        if let Some(e) = progress_error.into_inner() {
            return Err(e);
        }
        // Dropping `runtime_model` frees its weights.
        check_cancel(cancel)?;

        // Step 10: the model and its task's parts.
        let task = match pipeline.task {
            polypous_polyp::model::Task::TextGeneration => Task::TextGeneration,
            polypous_polyp::model::Task::Graph => Task::Graph,
        };
        let runtime_model = Arc::new(runtime_model);
        let text = match task {
            Task::TextGeneration => Some(text_parts(
                &check,
                pipeline,
                built,
                &runtime_model,
                &error_file,
            )?),
            Task::Graph => None,
        };
        let storage = |name: &str| -> String {
            map.and_then(|m| m.entries.iter().find(|e| e.param == name))
                .map_or_else(String::new, |e| e.storage_dtype.name())
        };
        let mut info = model_info(&graph.graph, &runtime_model, &storage);
        info.definition = Some(DefinitionInfo {
            id: polyp.id().to_string(),
            version: polyp.version().to_string(),
            origin,
            file: def_file,
        });
        info.task = Some(task);
        tracing::info!(
            definition = polyp.id(),
            device = %device,
            compute_dtype = %compute_dtype,
            kv_cache_dtype = kv_cache_dtype.as_str(),
            params = info.params.len(),
            "loaded a pretrained model"
        );
        let runtime_model = Arc::try_unwrap(runtime_model)
            .map_err(|_| internal("the loaded model is still shared".into()))?;
        let model = Model::new(
            Graph::from_ir(graph.graph.clone()),
            info.clone(),
            None,
            runtime_model,
            Some(Pretrained { task, text }),
            self.device_timeout(),
        );
        emit(LoadEvent::Loaded { info })?;
        Ok(model)
    }

    /// §7.2: the definition by request (an id, or a file read and validated now) or by `match`.
    fn select(
        &self,
        source: &polypous_polyp::source::ModelSource,
        definition: Option<&DefinitionRef>,
        model_path: &Path,
    ) -> Result<(Selection, bool), Error> {
        let diag = |d: Diagnostic, file: Option<&Path>| {
            definition_error(
                LOAD_PREFIX,
                std::slice::from_ref(&d),
                file.or(Some(model_path)),
            )
        };
        match definition {
            Some(DefinitionRef::Path(file)) => {
                let bytes = polypous_polyp::validate::read_file(file).map_err(|e| {
                    Error::new(
                        ErrorKind::Io,
                        format!(
                            "{LOAD_PREFIX}could not read the definition {}: {e}.",
                            file.display()
                        ),
                    )
                    .with_details(e.to_string())
                    .with_file(file)
                })?;
                let outcome = Polyp::parse(&bytes);
                let Some(polyp) = outcome.polyp else {
                    return Err(definition_error(
                        LOAD_PREFIX,
                        &outcome.diagnostics.items,
                        Some(file),
                    ));
                };
                Ok((
                    Selection {
                        polyp,
                        origin: Origin::Registered(Some(file.clone())),
                        score: None,
                    },
                    true,
                ))
            }
            Some(DefinitionRef::Id(id)) => {
                let registry = self
                    .registry()
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                registry
                    .resolve_id(id)
                    .map(|s| (s, false))
                    .map_err(|d| diag(d, None))
            }
            None => {
                let registry = self
                    .registry()
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                registry
                    .resolve(source)
                    .map(|s| (s, false))
                    .map_err(|d| diag(d, None))
            }
        }
    }
}

/// The text-generation parts of a load (pipelines.md §2): the renderer, the config, and a
/// pipeline built once on the runtime model to check the graph contract the loop relies on.
fn text_parts(
    check: &polypous_polyp::polyp::ModelCheck,
    pipeline: &polypous_polyp::model::Pipeline,
    built: Option<BuiltComponents>,
    runtime_model: &Arc<polypous_runtime::Model>,
    error_file: &Path,
) -> Result<TextParts, Error> {
    let components = pipeline
        .components
        .as_ref()
        .ok_or_else(|| internal("a text-generation pipeline without components".into()))?;
    let values = check
        .pipeline
        .as_ref()
        .ok_or_else(|| internal("a text-generation pipeline without values".into()))?;
    let built = built.ok_or_else(|| internal("the components were not built".into()))?;
    let pipeline_error = |e: polypous_pipelines::PipelineError| {
        let kind = match e.kind() {
            polypous_pipelines::PipelineErrorKind::UnsupportedModel => ErrorKind::UnsupportedModel,
            polypous_pipelines::PipelineErrorKind::UnsupportedOperation => {
                ErrorKind::UnsupportedOperation
            }
            _ => ErrorKind::Internal,
        };
        let mut error = Error::new(
            kind,
            crate::model::sentence(format!("{LOAD_PREFIX}{}", e.message())),
        )
        .with_file(error_file);
        if let Some(d) = e.details() {
            error = error.with_details(d.to_string());
        }
        error
    };
    let config =
        TextGenerationConfig::from_values(values, &components.sampler).map_err(pipeline_error)?;
    let (template, origin) = match built.chat_template.template {
        Some((t, o)) => (Some(t), Some(o)),
        None => (None, None),
    };
    let renderer = PromptRenderer::new(built.tokenizer, template);
    // The contract that `TextPipeline` checks; the definition's checks already ran it.
    drop(
        TextPipeline::new(runtime_model.clone(), renderer.clone(), config.clone())
            .map_err(pipeline_error)?,
    );
    Ok(TextParts {
        renderer,
        config,
        chat_template: origin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EngineConfig;

    /// public-api.md §1.5: a weight stored in a type that can't be loaded (runtime.md §2 step 2)
    /// is `UnsupportedModel` with the tensor and the model file in `context`. Built from the
    /// runtime error directly, so no file of such a type is needed.
    #[test]
    fn an_unloadable_weight_type_is_unsupported_model_with_tensor_and_file() {
        use polypous_formats::gguf::GgmlType;
        use polypous_polyp::source::StorageDtype;
        use polypous_polyp::weights::{ResolvedEntry, ResolvedWeightMap};
        use polypous_runtime::WeightProblem;

        let file = PathBuf::from("models/m.gguf");
        let map = ResolvedWeightMap {
            graph: "decoder".into(),
            entries: vec![ResolvedEntry {
                param: "layers.0.attn_q.weight".into(),
                file: file.clone(),
                tensor: "blk.0.attn_q.weight".into(),
                storage_dtype: StorageDtype::Ggml(GgmlType::Q8_1),
                shape: vec![256, 256],
                byte_range: 0..10,
                host_transform: vec![],
            }],
        };
        for stored in ["Q8_1", "Q8_K", "Q1_0", "Q2_0", "F8_E4M3", "F64"] {
            let error = RuntimeError::Weight {
                tensor: "layers.0.attn_q.weight".into(),
                problem: WeightProblem::UnsupportedStorage {
                    stored: stored.into(),
                },
            };
            let e = upload_error(error, Some(&map));
            assert_eq!(e.kind, ErrorKind::UnsupportedModel, "{stored}");
            assert!(
                e.message.starts_with("Could not load the model: ") && e.message.contains(stored),
                "{}",
                e.message
            );
            assert!(
                e.message.contains("layers.0.attn_q.weight"),
                "{}",
                e.message
            );
            assert_eq!(e.context.tensor.as_deref(), Some("blk.0.attn_q.weight"));
            assert_eq!(e.context.file.as_deref(), Some(file.to_str().unwrap()));
        }
        // A cancelled upload is `Cancelled`; an error about no param keeps the runtime's context.
        let e = upload_error(
            RuntimeError::LoadCancelled { before: "w".into() },
            Some(&map),
        );
        assert_eq!(e.kind, ErrorKind::Cancelled);
    }

    fn cpu_engine() -> Engine {
        let cpu = serde_json::json!({
            "id": {"backend": "cpu"}, "backend": "cpu", "name": "test cpu", "vendor": null,
            "driver": null, "kind": "cpu", "dedicated_memory": null, "free_memory": null,
            "unified_memory": true,
            "identity": { "pci_bus_id": null, "luid": null, "registry_id": null },
            "capabilities": { "f16": true, "bf16": true, "subgroup_size_min": null,
                "subgroup_size_max": null, "max_buffer_size": null, "max_shared_memory": null,
                "compute_units": null },
            "status": {"state": "available", "isolated": true}, "physical_gpu": null,
            "primary": false
        });
        let config = serde_json::json!({ "probe_report": { "devices": [cpu], "isolated": true } });
        Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap()
    }

    fn tiny(path: &str) -> Option<PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/cache/llm-tiny")
            .join(path);
        if p.exists() {
            Some(p)
        } else {
            eprintln!(
                "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
                p.display()
            );
            None
        }
    }

    /// What a text-generation load keeps for `Model::text_generation` (#150 part B): the tokenizer
    /// and template in the renderer, the definition's values, and a pipeline that builds on them.
    #[test]
    fn a_text_generation_load_keeps_the_task_parts() {
        let Some(path) = tiny("llama_gqa/llama_gqa-q4_k_m.gguf") else {
            return;
        };
        let engine = cpu_engine();
        let options = LoadOptions {
            kv_cache_dtype: KvCacheDtype::F32,
            ..LoadOptions::default()
        };
        let model = engine
            .load(
                ModelSource::path(&path),
                options,
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap();
        let p = model.pretrained().unwrap();
        assert_eq!(p.task, Task::TextGeneration);
        let text = p.text.as_ref().unwrap();
        assert_eq!(text.renderer.tokenizer().n_vocab(), 512);
        assert!(text.renderer.tokenizer().adds_bos());
        assert_eq!(text.renderer.tokenizer().eog(), &[1]);
        // The tiny GGUF has no chat template: `llama.polyp`'s fallback.
        assert_eq!(text.chat_template, Some(ChatTemplateOrigin::Fallback));
        assert!(text.renderer.template().is_some());
        let c = &text.config;
        assert_eq!(
            (c.tokens.as_str(), c.past.as_str(), c.logits.as_str()),
            ("tokens", "past", "logits")
        );
        assert_eq!(
            (c.context_dim.as_str(), c.context_limit, c.context_default),
            ("ctx", 512, 512)
        );
        // Part B's construction.
        let pipeline = TextPipeline::new(
            model.runtime().unwrap(),
            text.renderer.clone(),
            text.config.clone(),
        )
        .unwrap();
        let rendered = pipeline
            .renderer()
            .render_prompt(&polypous_pipelines::TextRequest::prompt("Alice"))
            .unwrap();
        assert_eq!(rendered.tokens[0], 0);
        drop(pipeline);
        model.close();
        assert!(model.runtime().is_err());
    }
}
