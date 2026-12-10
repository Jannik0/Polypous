//! `polyp validate` (public-api.md §1.5, "CLI"; polyp-format.md §13).

use std::path::PathBuf;

use polypous::polyp::{self, PolypValidateOptions, PolypValidationReport};
use polypous::{ComputeDtype, ModelSource};

use crate::graphs::CliError;

/// Exit code of `polyp validate` for an invalid definition (`1` is an error, `2` a usage error).
pub(crate) const EXIT_INVALID_DEFINITION: u8 = 3;

/// Options of `polyp validate`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PolypValidateArgs {
    pub file: PathBuf,
    pub weights: Option<PathBuf>,
    pub compute_dtype: ComputeDtype,
    pub kv_cache_dtype: ComputeDtype,
    pub json: bool,
}

/// Parses the arguments after `validate`.
pub(crate) fn parse(args: &[String]) -> Result<PolypValidateArgs, String> {
    let mut file = None;
    let mut weights = None;
    let mut compute_dtype = ComputeDtype::F32;
    let mut kv_cache_dtype = ComputeDtype::F16;
    let mut json = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .cloned()
                .ok_or_else(|| format!("`{arg}` needs a value"))
        };
        match arg.as_str() {
            "--json" => json = true,
            "--weights" => weights = Some(PathBuf::from(value()?)),
            "--compute-dtype" => compute_dtype = crate::graphs::parse_compute_dtype(&value()?)?,
            "--kv-cache-dtype" => {
                let text = value()?;
                kv_cache_dtype = crate::graphs::parse_compute_dtype(&text)
                    .map_err(|_| format!("unknown KV cache dtype `{text}` (f16, f32, bf16)"))?;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown argument for `validate`: {other}"));
            }
            other if file.is_none() => file = Some(PathBuf::from(other)),
            other => {
                return Err(format!(
                    "`validate` takes one .polyp file, got also {other}"
                ));
            }
        }
    }
    Ok(PolypValidateArgs {
        file: file.ok_or_else(|| "`validate` needs a .polyp file".to_string())?,
        weights,
        compute_dtype,
        kv_cache_dtype,
        json,
    })
}

/// Runs `polyp validate`: the output and whether the definition is valid.
pub(crate) fn validate(args: &PolypValidateArgs) -> Result<(String, bool), CliError> {
    let mut options = PolypValidateOptions::default();
    options.weights = args.weights.as_ref().map(ModelSource::path);
    options.compute_dtype = args.compute_dtype;
    options.kv_cache_dtype = args.kv_cache_dtype;
    let report = polyp::validate(&args.file, &options)?;
    let text = if args.json {
        format!("{}\n", report.to_json())
    } else {
        render(&report)
    };
    Ok((text, report.valid))
}

fn json_value(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The text output: one line per diagnostic, then `valid` or `invalid` with the counts; with a
/// model and a valid result also the definition, the hyperparameters and the weight summary.
pub(crate) fn render(report: &PolypValidationReport) -> String {
    let mut out = String::new();
    for d in &report.diagnostics {
        out.push_str(&format!("{d}\n"));
    }
    let (errors, warnings) = report.counts();
    let plural = |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    out.push_str(&format!(
        "{} ({}, {})\n",
        if report.valid { "valid" } else { "invalid" },
        plural(errors, "error"),
        plural(warnings, "warning")
    ));
    if report.valid
        && let Some(m) = &report.model
    {
        if let Some(def) = &report.definition {
            out.push_str(&format!(
                "definition: {} {} ({}model {} {})\n",
                def.id,
                def.version,
                if m.matched {
                    ""
                } else {
                    "not matched by its `match`, "
                },
                m.source.format,
                m.source.path
            ));
        }
        out.push_str("hyperparameters:\n");
        for (k, v) in &m.hyperparameters.0 {
            out.push_str(&format!("  {k} = {}\n", json_value(v)));
        }
        for g in &m.graphs {
            out.push_str(&format!(
                "graph {}: {} params, {} nodes\n",
                g.name, g.params, g.nodes
            ));
        }
        let w = &m.weights;
        let total: u64 = w.bytes_by_storage.values().sum();
        let by: Vec<String> = w
            .bytes_by_storage
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect();
        out.push_str(&format!(
            "weights: {} tensors mapped, {} unmapped, {total} bytes ({})\n",
            w.tensors_mapped,
            w.tensors_unmapped,
            by.join(", ")
        ));
        if !w.dequantized.is_empty() {
            out.push_str(&format!(
                "dequantized when loading: {}\n",
                w.dequantized.join(", ")
            ));
        }
    }
    out
}
