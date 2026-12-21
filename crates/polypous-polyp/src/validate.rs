//! `polyp validate` (`docs/specs/polyp-format.md` §13): a definition alone, or against a model.

use std::path::{Path, PathBuf};

use crate::diag::Diagnostics;
use crate::hyper::LoadValues;
use crate::pipeline::ComponentHook;
use crate::polyp::{CheckOptions, Header, Mode, ModelCheck, Polyp};
use crate::source::{ModelSource, OpenError, OpenFailure, SourceFormat};

/// Options of [`validate`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ValidateOptions {
    /// The model to check against (`--weights`), and its format.
    pub weights: Option<(PathBuf, SourceFormat)>,
    /// The `@load` values.
    pub load: LoadValues,
}

/// The model part of a [`Report`].
#[derive(Debug, Clone)]
pub struct ModelReport {
    /// The model's path.
    pub path: PathBuf,
    /// `gguf` or `hf`.
    pub kind: crate::model::SourceKind,
    /// The checks' results.
    pub check: ModelCheck,
}

impl ModelReport {
    /// Whether the definition's `match` selects the model.
    pub fn matched(&self) -> bool {
        self.check.score.is_some()
    }
}

/// The result of [`validate`] (public-api.md §1.5, `PolypValidationReport`).
#[derive(Debug, Clone, Default)]
pub struct Report {
    /// Every diagnostic, in the order the checks ran.
    pub diagnostics: Diagnostics,
    /// `id` and `version` if the header parsed.
    pub header: Option<Header>,
    /// The model checks; `None` without a model, or if the checks stopped before it.
    pub model: Option<ModelReport>,
}

impl Report {
    /// Whether no diagnostic is an error.
    pub fn valid(&self) -> bool {
        !self.diagnostics.has_errors()
    }
}

/// Validates a definition (§13): the file, the header, every expression and template string
/// statically, the component hook's definition checks (the chat templates compile), and, with a
/// model, §12 steps 1 and 3–7 for every graph.
///
/// # Errors
///
/// Only if the model source can't be opened: unreadable (`Io`), of an unknown or unsupported
/// format, or malformed. Everything else is in the report.
pub fn validate(
    bytes: &[u8],
    options: &ValidateOptions,
    components: Option<&dyn ComponentHook>,
) -> Result<Report, OpenError> {
    let outcome = Polyp::parse(bytes);
    let mut report = Report {
        diagnostics: outcome.diagnostics,
        header: outcome.header,
        model: None,
    };
    // The checks of the definition that need the component hook (pipelines.md §2.4: its chat
    // templates compile), without a model.
    if let (Some(polyp), Some(hook)) = (&outcome.polyp, components)
        && let Some(c) = &polyp.definition().pipeline.components
    {
        hook.check_definition(c, &mut report.diagnostics);
        if report.diagnostics.has_errors() {
            return Ok(report);
        }
    }
    let (Some(polyp), Some((path, format))) = (outcome.polyp, &options.weights) else {
        return Ok(report);
    };
    let source = match ModelSource::open(path, *format) {
        Ok(s) => s,
        Err(OpenFailure::Error(e)) => return Err(e),
        Err(OpenFailure::Diagnostic(d)) => {
            report.diagnostics.push(d);
            return Ok(report);
        }
    };
    let check = polyp.check_model(
        &source,
        &CheckOptions {
            load: &options.load,
            mode: Mode::Validate,
            components,
            on_stage: None,
        },
    );
    report.diagnostics.extend(check.diagnostics.clone());
    report.model = Some(ModelReport {
        path: path.clone(),
        kind: source.kind(),
        check,
    });
    Ok(report)
}

/// Reads a `.polyp` file for [`validate`] (at most one byte more than the 16 MiB limit).
///
/// # Errors
///
/// The I/O error.
pub fn read_file(path: &Path) -> std::io::Result<Vec<u8>> {
    crate::registry::read_capped(path)
}
