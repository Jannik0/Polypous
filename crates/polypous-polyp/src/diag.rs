//! Diagnostics: the stable codes of `docs/specs/polyp-format.md` §3.4 and their JSON form.
//!
//! Validation collects every error it can (§3.4); problems are data ([`Diagnostic`]), not `Err`.

use std::fmt;

use polypous_ir::ErrorCode as IrCode;

macro_rules! codes {
    ($( $(#[$doc:meta])* $variant:ident => $code:literal, $class:ident, )*) => {
        /// A stable diagnostic code of polyp-format.md §3.4, or a Graph IR code of an instantiated
        /// graph (§9.4).
        ///
        /// The string form ([`Code::as_str`]) is the stable identifier; new codes may be added.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum Code {
            $( $(#[$doc])* $variant, )*
            /// A Graph IR code (graph-ir.md §4.2) of an instantiated graph.
            Graph(IrCode),
        }

        impl Code {
            /// Every code of polyp-format.md §3.4 (without the Graph IR codes), in table order.
            pub const ALL: &'static [Code] = &[ $( Code::$variant, )* ];

            /// The stable `snake_case` string.
            pub fn as_str(self) -> &'static str {
                match self {
                    $( Code::$variant => $code, )*
                    Code::Graph(code) => code.as_str(),
                }
            }

            /// The class (`polypous::ErrorKind`) of an error with this code, as §3.4's table
            /// gives it; `None` for the warning codes. `invalid_transform` is `InvalidInput` here;
            /// at load time (§10.6) it is `UnsupportedModel` ([`Diagnostic::load_error`]).
            pub fn class(self) -> Option<ErrorClass> {
                match self {
                    $( Code::$variant => codes!(@class $class), )*
                    Code::Graph(_) => Some(ErrorClass::UnsupportedModel),
                }
            }

            /// Looks a code of §3.4 up by its string (Graph IR codes included).
            pub fn from_code(code: &str) -> Option<Code> {
                match code {
                    $( $code => Some(Code::$variant), )*
                    other => IrCode::from_code(other).map(Code::Graph),
                }
            }
        }
    };
    (@class input) => { Some(ErrorClass::InvalidInput) };
    (@class model) => { Some(ErrorClass::UnsupportedModel) };
    (@class warning) => { None };
}

codes! {
    /// Not UTF-8 JSON, a BOM, a duplicate key, a wrong JSON type for a field.
    InvalidJson => "invalid_json", input,
    /// The file or its JSON value count is over the limit (§3.3).
    DocumentTooLarge => "document_too_large", input,
    /// JSON nesting is over the limit (§3.3).
    JsonTooDeep => "json_too_deep", input,
    /// A string is longer than its limit (§3.3).
    StringTooLong => "string_too_long", input,
    /// A list or object has more entries than its limit (§3.3).
    TooManyItems => "too_many_items", input,
    /// `format` or `format_version` (§3.2).
    UnsupportedFormat => "unsupported_format", input,
    /// A field this spec doesn't define.
    UnknownField => "unknown_field", input,
    /// A required field is absent.
    MissingField => "missing_field", input,
    /// A value outside its allowed set (an enum, a range, a float for an integer).
    InvalidValue => "invalid_value", input,
    /// `id` breaks §4.1.
    InvalidId => "invalid_id", input,
    /// `id` uses the reserved `polypous.` prefix (§4.1).
    ReservedId => "reserved_id", input,
    /// A malformed `version` (§4.2).
    InvalidVersion => "invalid_version", input,
    /// A malformed version requirement (§4.2).
    InvalidVersionReq => "invalid_version_req", input,
    /// `requires.polypous` doesn't match this Polypous (§4.3).
    UnsupportedPolypousVersion => "unsupported_polypous_version", model,
    /// An opset (version) this Polypous doesn't support (§4.3).
    UnsupportedOpset => "unsupported_opset", model,
    /// An expression doesn't parse (§5.2).
    ExpressionSyntax => "expression_syntax", input,
    /// A malformed template string (§5.1).
    TemplateSyntax => "template_syntax", input,
    /// An expression is too long or too deep (§5.2).
    ExpressionTooComplex => "expression_too_complex", input,
    /// An undefined name (§5.6).
    UnknownName => "unknown_name", input,
    /// A function that isn't in the catalog (§5.5).
    UnknownFunction => "unknown_function", input,
    /// A type error (§5.3).
    TypeMismatch => "type_mismatch", input,
    /// A wrong number or type of function arguments (§5.5).
    InvalidArguments => "invalid_arguments", input,
    /// A malformed hyperparameter entry or name (§8.1, §5.6).
    InvalidHyperparameter => "invalid_hyperparameter", input,
    /// Hyperparameters depend on each other in a cycle (§8.4).
    HyperparameterCycle => "hyperparameter_cycle", input,
    /// The model lacks a value (§8.2, §8.3, §6.2).
    MetadataMissing => "metadata_missing", model,
    /// The model has a value of the wrong type (§8.2).
    MetadataType => "metadata_type", model,
    /// Evaluation failed: overflow, division by zero, a non-finite float, an index or domain
    /// error (§5.7).
    EvaluationError => "evaluation_error", model,
    /// A check is false (§8.5).
    CheckFailed => "check_failed", model,
    /// A name that isn't a graph (§9, §10, §11).
    UnknownGraph => "unknown_graph", input,
    /// A `when`/`else` error (§9.3).
    InvalidWhen => "invalid_when", input,
    /// An `expand` error (§9.2).
    InvalidExpand => "invalid_expand", input,
    /// A weight rule maps no declared param (§10.2).
    UnmatchedRule => "unmatched_rule", input,
    /// Two weight rules map the same param (§10.2).
    AmbiguousParam => "ambiguous_param", input,
    /// A transform's fields or its input shape are invalid (§10.3).
    InvalidTransform => "invalid_transform", input,
    /// A declared param that no rule maps (§10.6).
    UnmappedParam => "unmapped_param", model,
    /// A mapped param whose rule has no name for the model's source (§10.6).
    MissingSourceRule => "missing_source_rule", model,
    /// A tensor the model lacks (§10.6).
    MissingTensor => "missing_tensor", model,
    /// The shape after the transforms differs from the declared param shape (§10.6).
    WeightShapeMismatch => "weight_shape_mismatch", model,
    /// A tensor's storage dtype can't be loaded (§10.6).
    UnsupportedWeightDtype => "unsupported_weight_dtype", model,
    /// An unknown pipeline task (§11).
    UnknownTask => "unknown_task", input,
    /// An unknown component role or kind (§11).
    UnknownComponent => "unknown_component", input,
    /// A component's fields are invalid (§11).
    InvalidComponent => "invalid_component", input,
    /// The graph doesn't fit the task's contract (§11.2).
    PipelineGraphMismatch => "pipeline_graph_mismatch", input,
    /// The model's tokenizer can't be used (pipelines.md §2.3).
    UnsupportedTokenizer => "unsupported_tokenizer", model,
    /// The model's chat template can't be used (pipelines.md §2.4).
    ChatTemplateError => "chat_template_error", model,
    /// No registered definition matches the model (§7.2).
    NoMatchingDefinition => "no_matching_definition", model,
    /// Several definitions match with the same score (§7.2).
    AmbiguousDefinition => "ambiguous_definition", input,
    /// No registered definition has the requested id (§7.2).
    UnknownDefinition => "unknown_definition", input,
    /// Two files of one registration have the same id and version (§7.3).
    DuplicateDefinition => "duplicate_definition", input,
    /// Warning: a tensor of the model that no rule maps and no pattern ignores (§10.5).
    UnmappedTensor => "unmapped_tensor", warning,
    /// Warning: a quantized tensor is dequantized when loading (§10.4).
    DequantizedWeight => "dequantized_weight", warning,
    /// Warning: the definition's `match` doesn't select the model (§13).
    NotMatched => "not_matched", warning,
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Who is at fault for an error (§3.4): the `polypous::ErrorKind` that `Engine::load` reports when
/// the first error has this class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorClass {
    /// The definition (or the registry) is at fault: `InvalidInput`.
    InvalidInput,
    /// The definition is fine, but the model doesn't fit it or this Polypous can't run it:
    /// `UnsupportedModel`.
    UnsupportedModel,
}

/// `error` or `warning`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Severity {
    /// An error: the definition is not valid (for this model).
    Error,
    /// A warning: reported, never fails validation or loading.
    Warning,
}

impl Severity {
    /// `"error"` or `"warning"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
        }
    }
}

/// One diagnostic (§3.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// Error or warning.
    pub severity: Severity,
    /// The stable code.
    pub code: Code,
    /// The class of an error (`None` for warnings).
    pub class: Option<ErrorClass>,
    /// RFC 6901 pointer into the `.polyp`; `""` is the whole file.
    pub pointer: String,
    /// Human-readable description.
    pub message: String,
    /// The graph name, for diagnostics about a graph (§9.4, §10, §11).
    pub graph: Option<String>,
    /// Pointer into the instantiated graph, for Graph IR diagnostics (§9.4).
    pub graph_pointer: Option<String>,
    /// Node id, as in graph-ir.md §4.
    pub node: Option<String>,
    /// Param or model tensor name (§10).
    pub tensor: Option<String>,
}

impl Diagnostic {
    /// An error with `code`'s class (§3.4).
    pub fn error(code: Code, pointer: impl Into<String>, message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Error,
            code,
            class: code.class().or(Some(ErrorClass::InvalidInput)),
            pointer: pointer.into(),
            message: message.into(),
            graph: None,
            graph_pointer: None,
            node: None,
            tensor: None,
        }
    }

    /// An error found while checking a definition against a model (§10.6), class
    /// `UnsupportedModel` whatever the code's static class is (`invalid_transform`).
    pub fn load_error(code: Code, pointer: impl Into<String>, message: impl Into<String>) -> Self {
        let mut d = Diagnostic::error(code, pointer, message);
        d.class = Some(ErrorClass::UnsupportedModel);
        d
    }

    /// A warning.
    pub fn warning(code: Code, pointer: impl Into<String>, message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Warning,
            class: None,
            ..Diagnostic::error(code, pointer, message)
        }
    }

    /// Sets the graph.
    pub fn with_graph(mut self, graph: impl Into<String>) -> Self {
        self.graph = Some(graph.into());
        self
    }

    /// Sets the pointer into the instantiated graph.
    pub fn with_graph_pointer(mut self, pointer: impl Into<String>) -> Self {
        self.graph_pointer = Some(pointer.into());
        self
    }

    /// Sets the node id.
    pub fn with_node(mut self, node: impl Into<String>) -> Self {
        self.node = Some(node.into());
        self
    }

    /// Sets the param or tensor name.
    pub fn with_tensor(mut self, tensor: impl Into<String>) -> Self {
        self.tensor = Some(tensor.into());
        self
    }

    /// Whether this is an error.
    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.severity.as_str(), self.code)?;
        let pointer = if self.pointer.is_empty() {
            "/"
        } else {
            &self.pointer
        };
        write!(f, " at {pointer}")?;
        if let Some(graph) = &self.graph {
            write!(f, " (graph `{graph}`")?;
            if let Some(p) = &self.graph_pointer {
                write!(f, " at {}", if p.is_empty() { "/" } else { p })?;
            }
            f.write_str(")")?;
        }
        if let Some(node) = &self.node {
            write!(f, " (node `{node}`)")?;
        }
        if let Some(tensor) = &self.tensor {
            write!(f, " (tensor `{tensor}`)")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// A list of diagnostics in the order the checks ran.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Diagnostics {
    /// The diagnostics.
    pub items: Vec<Diagnostic>,
}

impl Diagnostics {
    /// Adds a diagnostic.
    pub fn push(&mut self, d: Diagnostic) {
        self.items.push(d);
    }

    /// Adds an error.
    pub fn error(&mut self, code: Code, pointer: impl Into<String>, message: impl Into<String>) {
        self.items.push(Diagnostic::error(code, pointer, message));
    }

    /// Whether any diagnostic is an error.
    pub fn has_errors(&self) -> bool {
        self.items.iter().any(Diagnostic::is_error)
    }

    /// Whether some diagnostic has `code`.
    pub fn has(&self, code: Code) -> bool {
        self.items.iter().any(|d| d.code == code)
    }

    /// The number of errors.
    pub fn error_count(&self) -> usize {
        self.items.iter().filter(|d| d.is_error()).count()
    }

    /// The first error.
    pub fn first_error(&self) -> Option<&Diagnostic> {
        self.items.iter().find(|d| d.is_error())
    }

    /// Appends every diagnostic of `other`.
    pub fn extend(&mut self, other: Diagnostics) {
        self.items.extend(other.items);
    }
}

impl fmt::Display for Diagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.items.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{d}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_unique_and_round_trip() {
        // The §3.4 table: 49 error codes and 3 warning codes.
        assert_eq!(Code::ALL.len(), 52);
        let mut seen = std::collections::HashSet::new();
        for &c in Code::ALL {
            assert!(seen.insert(c.as_str()), "{c}");
            assert_eq!(Code::from_code(c.as_str()), Some(c));
        }
        assert_eq!(
            Code::from_code("shape_mismatch"),
            Some(Code::Graph(IrCode::ShapeMismatch))
        );
        assert_eq!(Code::UnmappedTensor.class(), None);
        assert_eq!(
            Code::CheckFailed.class(),
            Some(ErrorClass::UnsupportedModel)
        );
    }
}
