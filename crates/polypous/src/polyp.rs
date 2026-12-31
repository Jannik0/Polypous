//! `.polyp` definitions at the API boundary (public-api.md §1.5): [`validate`], [`validate_json`],
//! their options and report, and [`ModelSource`].
//!
//! A thin layer over `polypous-polyp` (polyp-format.md): the report's JSON is the documented form,
//! and every error is a [`crate::Error`].

use std::fmt;
use std::path::{Path, PathBuf};

use polypous_polyp::diag::{Diagnostic, ErrorClass, Severity};
use polypous_polyp::source::{OpenError, OpenErrorKind, SourceFormat};
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::engine::object_from_json;
use crate::error::{Error, ErrorKind, guard};
use crate::tensor::ComputeDtype;

/// How a model source's files are read (public-api.md §1.5). JSON: `"auto"` (default), `"gguf"`,
/// `"hf"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelFormat {
    /// `hf` for a directory, `gguf` for a file whose first four bytes are `GGUF`.
    #[default]
    Auto,
    /// A GGUF file.
    Gguf,
    /// A Hugging Face model directory.
    Hf,
}

impl ModelFormat {
    /// The stable name, the same as in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelFormat::Auto => "auto",
            ModelFormat::Gguf => "gguf",
            ModelFormat::Hf => "hf",
        }
    }

    pub(crate) fn to_polyp(self) -> SourceFormat {
        match self {
            ModelFormat::Auto => SourceFormat::Auto,
            ModelFormat::Gguf => SourceFormat::Gguf,
            ModelFormat::Hf => SourceFormat::Hf,
        }
    }
}

/// Where a model's files are (public-api.md §1.5). Plain data.
///
/// JSON: `{"path": "models/llama-3-8b", "format": "auto"}`; `format` is optional, unknown fields
/// are rejected.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ModelSource {
    /// A GGUF file or an HF directory.
    pub path: PathBuf,
    /// How to read it.
    #[serde(default)]
    pub format: ModelFormat,
}

impl ModelSource {
    /// A file or directory, format `auto`.
    pub fn path(path: impl AsRef<Path>) -> ModelSource {
        ModelSource {
            path: path.as_ref().to_path_buf(),
            format: ModelFormat::Auto,
        }
    }

    /// A GGUF file.
    pub fn gguf(path: impl AsRef<Path>) -> ModelSource {
        ModelSource {
            path: path.as_ref().to_path_buf(),
            format: ModelFormat::Gguf,
        }
    }

    /// A Hugging Face model directory.
    pub fn hf_dir(path: impl AsRef<Path>) -> ModelSource {
        ModelSource {
            path: path.as_ref().to_path_buf(),
            format: ModelFormat::Hf,
        }
    }

    /// Reads a source from its JSON form (public-api.md §2 rule 3).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] if `json` is not a JSON object of known fields.
    pub fn from_json(json: &str) -> Result<ModelSource, Error> {
        guard("model_source_from_json", || {
            object_from_json(json, "The model source is not valid.")
        })
    }

    /// The source's JSON form.
    pub fn to_json(&self) -> String {
        // A path and an enum: serializing cannot fail.
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// The `@load.index_dtype` value (polyp-format.md §5.6). JSON: `"i64"` (default) or `"i32"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IndexDtype {
    /// `i64`.
    #[default]
    I64,
    /// `i32`.
    I32,
}

impl IndexDtype {
    /// The stable name, the same as in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            IndexDtype::I64 => "i64",
            IndexDtype::I32 => "i32",
        }
    }
}

fn default_kv_cache_dtype() -> ComputeDtype {
    ComputeDtype::F16
}

/// Options of [`validate`] (public-api.md §1.5).
///
/// JSON: `{"weights": ModelSource or null, "compute_dtype": "f32", "kv_cache_dtype": "f16",
/// "index_dtype": "i64"}`; every field optional, unknown fields rejected. The dtypes are the
/// `@load` values of polyp-format.md §5.6.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct PolypValidateOptions {
    /// A model to check the definition against (`polyp validate --weights`), or `None`.
    pub weights: Option<ModelSource>,
    /// `@load.compute_dtype`. Default `f32`.
    pub compute_dtype: ComputeDtype,
    /// `@load.kv_cache_dtype`: `f16` (default), `f32` or `bf16`.
    #[serde(default = "default_kv_cache_dtype")]
    pub kv_cache_dtype: ComputeDtype,
    /// `@load.index_dtype`. Default `i64`.
    pub index_dtype: IndexDtype,
}

impl Default for PolypValidateOptions {
    fn default() -> Self {
        PolypValidateOptions {
            weights: None,
            compute_dtype: ComputeDtype::F32,
            kv_cache_dtype: ComputeDtype::F16,
            index_dtype: IndexDtype::I64,
        }
    }
}

impl PolypValidateOptions {
    /// Reads options from their JSON form (public-api.md §2 rule 3).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] if `json` is not a JSON object of known fields.
    pub fn from_json(json: &str) -> Result<PolypValidateOptions, Error> {
        guard("polyp_validate_options_from_json", || {
            object_from_json(json, "The validation options are not valid.")
        })
    }

    /// The options' JSON form.
    pub fn to_json(&self) -> String {
        // Plain fields: serializing cannot fail.
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    fn to_polyp(&self) -> polypous_polyp::validate::ValidateOptions {
        polypous_polyp::validate::ValidateOptions {
            weights: self
                .weights
                .as_ref()
                .map(|w| (w.path.clone(), w.format.to_polyp())),
            load: polypous_polyp::hyper::LoadValues {
                compute_dtype: self.compute_dtype.as_str().to_string(),
                kv_cache_dtype: self.kv_cache_dtype.as_str().to_string(),
                index_dtype: self.index_dtype.as_str().to_string(),
            },
        }
    }
}

/// One diagnostic of a definition (polyp-format.md §3.4).
///
/// JSON: `{"severity": "error", "code": "type_mismatch", "pointer": "/hyperparameters/x/expr",
/// "message": "…", "graph": null, "graph_pointer": null, "node": null, "tensor": null}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypDiagnostic {
    /// `"error"` or `"warning"`.
    pub severity: String,
    /// The stable `snake_case` code of polyp-format.md §3.4 (or a Graph IR code).
    pub code: String,
    /// RFC 6901 pointer into the `.polyp`; `""` is the whole file.
    pub pointer: String,
    /// A human-readable description.
    pub message: String,
    /// The graph, for diagnostics about a graph.
    pub graph: Option<String>,
    /// A pointer into the instantiated graph, for Graph IR diagnostics.
    pub graph_pointer: Option<String>,
    /// A node id.
    pub node: Option<String>,
    /// A param or model tensor name.
    pub tensor: Option<String>,
}

impl PolypDiagnostic {
    fn from_polyp(d: &Diagnostic) -> PolypDiagnostic {
        PolypDiagnostic {
            severity: d.severity.as_str().to_string(),
            code: d.code.as_str().to_string(),
            pointer: d.pointer.clone(),
            message: d.message.clone(),
            graph: d.graph.clone(),
            graph_pointer: d.graph_pointer.clone(),
            node: d.node.clone(),
            tensor: d.tensor.clone(),
        }
    }
}

impl fmt::Display for PolypDiagnostic {
    /// `error type_mismatch /hyperparameters/x/expr: message (graph g, node n, tensor t)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pointer = if self.pointer.is_empty() {
            "/"
        } else {
            &self.pointer
        };
        write!(
            f,
            "{} {} {pointer}: {}",
            self.severity, self.code, self.message
        )?;
        let mut extra = Vec::new();
        if let Some(g) = &self.graph {
            match &self.graph_pointer {
                Some(p) => extra.push(format!(
                    "graph {g} at {}",
                    if p.is_empty() { "/" } else { p }
                )),
                None => extra.push(format!("graph {g}")),
            }
        }
        if let Some(n) = &self.node {
            extra.push(format!("node {n}"));
        }
        if let Some(t) = &self.tensor {
            extra.push(format!("tensor {t}"));
        }
        if !extra.is_empty() {
            write!(f, " ({})", extra.join(", "))?;
        }
        Ok(())
    }
}

/// A definition's id and version.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypDefinitionRef {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
}

/// The model a definition was checked against: `{"path": "…", "format": "gguf"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypSourceInfo {
    /// The path as given.
    pub path: String,
    /// `"gguf"` or `"hf"` (the format it was read as).
    pub format: String,
}

/// An instantiated graph: `{"name": "decoder", "params": 291, "nodes": 21}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypGraphSummary {
    /// The graph's name.
    pub name: String,
    /// Declared params after expanding.
    pub params: u64,
    /// Nodes in every scope (repeats not expanded).
    pub nodes: u64,
}

/// The weight maps' summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypWeightsSummary {
    /// Distinct model tensors the rules map.
    pub tensors_mapped: u64,
    /// Model tensors no rule maps and no pattern ignores.
    pub tensors_unmapped: u64,
    /// Bytes of the mapped data (after the leading views) by storage dtype (`"q4_k"`, `"f32"`, …).
    pub bytes_by_storage: std::collections::BTreeMap<String, u64>,
    /// Params with a host transform on a quantized tensor (dequantized when loading).
    pub dequantized: Vec<String>,
}

/// The model part of a [`PolypValidationReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypModelReport {
    /// The model.
    pub source: PolypSourceInfo,
    /// Whether the definition's `match` selects the model (polyp-format.md §13).
    pub matched: bool,
    /// The evaluated hyperparameters, in file order.
    pub hyperparameters: OrderedJsonMap,
    /// The instantiated graphs.
    pub graphs: Vec<PolypGraphSummary>,
    /// The weight maps.
    pub weights: PolypWeightsSummary,
}

/// A JSON object whose members keep their order (the hyperparameters in file order).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OrderedJsonMap(pub Vec<(String, serde_json::Value)>);

impl Serialize for OrderedJsonMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for OrderedJsonMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OrderedJsonMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OrderedJsonMap, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                    out.push((k, v));
                }
                Ok(OrderedJsonMap(out))
            }
        }
        deserializer.deserialize_map(V)
    }
}

/// The result of [`validate`] (public-api.md §1.5, polyp-format.md §13).
///
/// JSON: `{"valid": false, "diagnostics": […], "definition": {"id", "version"} or null,
/// "model": {…} or null}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PolypValidationReport {
    /// `true` iff no diagnostic has severity `error`.
    pub valid: bool,
    /// Every diagnostic, in the order the checks ran.
    pub diagnostics: Vec<PolypDiagnostic>,
    /// The definition's id and version; null if the header didn't parse.
    pub definition: Option<PolypDefinitionRef>,
    /// The model checks; null without weights, or if the checks stopped before them.
    pub model: Option<PolypModelReport>,
}

impl PolypValidationReport {
    /// The report's JSON form.
    pub fn to_json(&self) -> String {
        // Plain data with finite numbers: serializing cannot fail.
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// The number of errors and of warnings.
    pub fn counts(&self) -> (usize, usize) {
        let errors = self
            .diagnostics
            .iter()
            .filter(|d| d.severity == "error")
            .count();
        (errors, self.diagnostics.len() - errors)
    }

    fn from_polyp(r: &polypous_polyp::validate::Report) -> PolypValidationReport {
        let diagnostics: Vec<PolypDiagnostic> = r
            .diagnostics
            .items
            .iter()
            .map(PolypDiagnostic::from_polyp)
            .collect();
        let model = r.model.as_ref().map(|m| {
            let check = &m.check;
            let mut bytes_by_storage = std::collections::BTreeMap::new();
            let mut tensors = std::collections::BTreeSet::new();
            for map in &check.weight_maps {
                for e in &map.entries {
                    *bytes_by_storage
                        .entry(e.storage_dtype.name())
                        .or_insert(0u64) += e.bytes();
                    tensors.insert((e.file.clone(), e.tensor.clone()));
                }
            }
            let dequantized = check
                .diagnostics
                .items
                .iter()
                .filter(|d| d.code == polypous_polyp::diag::Code::DequantizedWeight)
                .filter_map(|d| {
                    // The warning names the tensor; the report lists the param.
                    check
                        .weight_maps
                        .iter()
                        .flat_map(|m| m.entries.iter())
                        .find(|e| {
                            Some(&e.tensor) == d.tensor.as_ref() && !e.host_transform.is_empty()
                        })
                        .map(|e| e.param.clone())
                })
                .collect();
            PolypModelReport {
                source: PolypSourceInfo {
                    path: m.path.display().to_string(),
                    format: m.kind.as_str().to_string(),
                },
                matched: m.matched(),
                hyperparameters: OrderedJsonMap(
                    check
                        .hyperparameters
                        .iter()
                        .map(|(k, v)| (k.clone(), val_to_json(v)))
                        .collect(),
                ),
                graphs: check
                    .graph_summaries()
                    .into_iter()
                    .map(|g| PolypGraphSummary {
                        name: g.name,
                        params: g.params as u64,
                        nodes: g.nodes as u64,
                    })
                    .collect(),
                weights: PolypWeightsSummary {
                    tensors_mapped: tensors.len() as u64,
                    tensors_unmapped: check.tensors_unmapped as u64,
                    bytes_by_storage,
                    dequantized,
                },
            }
        });
        PolypValidationReport {
            valid: !diagnostics.iter().any(|d| d.severity == "error"),
            diagnostics,
            definition: r.header.as_ref().map(|h| PolypDefinitionRef {
                id: h.id.clone(),
                version: h.version.clone(),
            }),
            model,
        }
    }
}

fn val_to_json(v: &polypous_polyp::expr::Val) -> serde_json::Value {
    use polypous_polyp::expr::Val;
    match v {
        Val::Int(x) => serde_json::Value::from(*x),
        Val::Float(x) => serde_json::Number::from_f64(*x)
            .map_or(serde_json::Value::Null, serde_json::Value::Number),
        Val::Bool(b) => serde_json::Value::Bool(*b),
        Val::Str(s) => serde_json::Value::String(s.to_string()),
        Val::IntArr(a) => {
            serde_json::Value::Array(a.iter().map(|&x| serde_json::Value::from(x)).collect())
        }
        Val::FloatArr(a) => serde_json::Value::Array(
            a.iter()
                .map(|&x| {
                    serde_json::Number::from_f64(x)
                        .map_or(serde_json::Value::Null, serde_json::Value::Number)
                })
                .collect(),
        ),
        Val::StrArr(a) => serde_json::Value::Array(
            a.iter()
                .map(|s| serde_json::Value::String(s.to_string()))
                .collect(),
        ),
    }
}

/// The `polypous::Error` of a model source that can't be opened (public-api.md §1.5, "Errors").
fn source_error(e: OpenError) -> Error {
    let kind = match e.kind {
        OpenErrorKind::Io => ErrorKind::Io,
        OpenErrorKind::Unsupported => ErrorKind::UnsupportedModel,
        OpenErrorKind::Malformed => ErrorKind::InvalidInput,
    };
    let mut error = Error::new(
        kind,
        format!("Could not validate the definition: {}.", e.message),
    );
    if let Some(f) = &e.file {
        error = error.with_file(f);
    }
    if let Some(t) = e.tensor {
        error = error.with_tensor(t);
    }
    error
}

/// The `polypous::ErrorKind` of a definition diagnostic's class (polyp-format.md §3.4).
pub(crate) fn kind_of_class(class: Option<ErrorClass>) -> ErrorKind {
    match class {
        Some(ErrorClass::UnsupportedModel) => ErrorKind::UnsupportedModel,
        _ => ErrorKind::InvalidInput,
    }
}

/// The error for a definition with errors (public-api.md §1.5, "Errors"): the kind of the first
/// error's class, its pointer in `context.pointer`, the file in `context.file` and every
/// diagnostic in `context.details`.
pub(crate) fn definition_error(
    prefix: &str,
    diagnostics: &[Diagnostic],
    file: Option<&Path>,
) -> Error {
    let first = diagnostics.iter().find(|d| d.severity == Severity::Error);
    let Some(first) = first else {
        return Error::new(
            ErrorKind::InvalidInput,
            format!("{prefix}the definition is not valid."),
        );
    };
    let more = diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .count()
        - 1;
    let tail = match more {
        0 => String::new(),
        1 => " (and 1 more error)".to_string(),
        n => format!(" (and {n} more errors)"),
    };
    let details: Vec<String> = diagnostics.iter().map(ToString::to_string).collect();
    let mut error = Error::new(
        kind_of_class(first.class),
        format!("{prefix}{}{tail}", first.message),
    )
    .with_details(details.join("\n"))
    .with_pointer(first.pointer.clone());
    if let Some(f) = file {
        error = error.with_file(f);
    }
    if let Some(n) = &first.node {
        error = error.with_node(n.clone());
    }
    if let Some(t) = &first.tensor {
        error = error.with_tensor(t.clone());
    }
    error
}

fn run(bytes: &[u8], options: &PolypValidateOptions) -> Result<PolypValidationReport, Error> {
    // With a model, the tokenizer is built (pipelines.md §2.3, polyp-format.md §12 step 6).
    let hook = polypous_pipelines::TokenizerHook;
    let report = polypous_polyp::validate::validate(bytes, &options.to_polyp(), Some(&hook))
        .map_err(source_error)?;
    Ok(PolypValidationReport::from_polyp(&report))
}

/// Checks a definition file, optionally against a model (polyp-format.md §13). No `Engine` and no
/// device needed.
///
/// # Errors
///
/// [`ErrorKind::Io`] if the `.polyp` file or a model file can't be read; a model source of an
/// unknown or unsupported format is [`ErrorKind::UnsupportedModel`], a malformed GGUF or
/// safetensors file [`ErrorKind::InvalidInput`]. Everything else is in the report.
pub fn validate(
    file: impl AsRef<Path>,
    options: &PolypValidateOptions,
) -> Result<PolypValidationReport, Error> {
    let file = file.as_ref();
    guard("polyp_validate", || {
        let bytes = polypous_polyp::validate::read_file(file).map_err(|e| {
            Error::new(
                ErrorKind::Io,
                format!("Could not read the definition {}: {e}.", file.display()),
            )
            .with_details(e.to_string())
            .with_file(file)
        })?;
        run(&bytes, options)
    })
}

/// [`validate`] for a definition given as a string.
///
/// # Errors
///
/// As [`validate`], for the model source.
pub fn validate_json(
    text: &str,
    options: &PolypValidateOptions,
) -> Result<PolypValidationReport, Error> {
    guard("polyp_validate", || run(text.as_bytes(), options))
}

/// The JSON Schema of `.polyp` files (polyp-format.md §3.5), as committed in
/// `docs/schemas/polyp-v1.schema.json`.
pub fn json_schema() -> String {
    polypous_polyp::model::schema_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_json() {
        let o = PolypValidateOptions::default();
        assert_eq!(
            o.to_json(),
            r#"{"weights":null,"compute_dtype":"f32","kv_cache_dtype":"f16","index_dtype":"i64"}"#
        );
        assert_eq!(PolypValidateOptions::from_json("{}").unwrap(), o);
        let o = PolypValidateOptions::from_json(
            r#"{"weights": {"path": "m.gguf"}, "kv_cache_dtype": "bf16", "index_dtype": "i32"}"#,
        )
        .unwrap();
        assert_eq!(o.weights, Some(ModelSource::path("m.gguf")));
        assert_eq!(o.kv_cache_dtype, ComputeDtype::Bf16);
        assert_eq!(o.index_dtype, IndexDtype::I32);
        assert_eq!(
            PolypValidateOptions::from_json(r#"{"x": 1}"#)
                .unwrap_err()
                .kind,
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ModelSource::from_json(r#"{"path": "d", "format": "hf"}"#).unwrap(),
            ModelSource::hf_dir("d")
        );
        assert!(ModelSource::from_json(r#"{"path": "d", "format": "onnx"}"#).is_err());
        assert_eq!(
            ModelSource::gguf("a").to_json(),
            r#"{"path":"a","format":"gguf"}"#
        );
    }

    #[test]
    fn definition_errors_map_to_kinds() {
        let invalid = Polyp_parse_errors("{}");
        let e = definition_error(
            "Could not register the definition: ",
            &invalid,
            Some(Path::new("x.polyp")),
        );
        assert_eq!(e.kind, ErrorKind::InvalidInput);
        assert_eq!(e.context.pointer.as_deref(), Some(""));
        assert_eq!(e.context.file.as_deref(), Some("x.polyp"));
        assert!(
            e.message
                .starts_with("Could not register the definition: missing `format`")
        );
        let model = vec![Diagnostic::error(
            polypous_polyp::diag::Code::CheckFailed,
            "/checks/0",
            "too small",
        )];
        let e = definition_error("Could not load the model: ", &model, None);
        assert_eq!(e.kind, ErrorKind::UnsupportedModel);
        assert_eq!(e.message, "Could not load the model: too small");
    }

    #[allow(non_snake_case)]
    fn Polyp_parse_errors(text: &str) -> Vec<Diagnostic> {
        polypous_polyp::polyp::Polyp::parse(text.as_bytes())
            .diagnostics
            .items
    }

    #[test]
    fn report_json_shape() {
        let report = validate_json("{", &PolypValidateOptions::default()).unwrap();
        assert_eq!(
            report.to_json(),
            r#"{"valid":false,"diagnostics":[{"severity":"error","code":"invalid_json","pointer":"","message":"invalid JSON: EOF while parsing an object at line 1 column 1","graph":null,"graph_pointer":null,"node":null,"tensor":null}],"definition":null,"model":null}"#
        );
        assert_eq!(report.counts(), (1, 0));
    }
}
