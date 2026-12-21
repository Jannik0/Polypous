//! A validated definition ([`Polyp`]) and the model checks of `docs/specs/polyp-format.md` §12
//! (steps 3–7): hyperparameters and checks, instantiation, the pipeline, the components and the
//! weight maps.

use std::sync::Arc;

use polypous_ir::json::Value;

use crate::check::{self, Compiled, POLYPOUS_VERSION};
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::Val;
use crate::hyper::{self, LoadValues};
use crate::instantiate::{self, InstantiatedGraph};
use crate::model::{Definition, Task, TokenizerComponent};
use crate::parse;
use crate::pipeline::{self, ComponentHook, PipelineValues};
use crate::source::ModelSource;
use crate::version::Version;
use crate::weights::{self, Mapped, ResolvedWeightMap};

/// A definition's `id` and `version`, as written (also for a file with errors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
}

/// A parsed and statically valid definition (§3–§11 without a model). Cheap to share (`Arc`).
#[derive(Debug, Clone)]
pub struct Polyp {
    definition: Definition,
    root: Value,
    compiled: Compiled,
    version: Version,
    bytes: Arc<[u8]>,
}

/// The result of [`Polyp::parse`].
#[derive(Debug, Clone)]
pub struct ParseOutcome {
    /// The definition, if it has no errors.
    pub polyp: Option<Arc<Polyp>>,
    /// Every diagnostic, in the order the checks ran.
    pub diagnostics: Diagnostics,
    /// `id` and `version` if the header parsed.
    pub header: Option<Header>,
}

/// How [`Polyp::check_model`] runs (§12, §13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// `polyp validate --weights`: every graph of the definition, every failure of a step, every
    /// failing check, and the `not_matched` warning.
    Validate,
    /// `Engine::load`: the pipeline's graph only; the first failing check stops.
    Load,
}

/// A stage of [`Polyp::check_model`] (§12 steps 3–7), as `Engine::load` reports it
/// (public-api.md §1.5, the `stage_started` load events).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Step 3: hyperparameters, then checks.
    Hyperparameters,
    /// Steps 4 and 5: instantiation, the pipeline contract and its values.
    Instantiate,
    /// Step 6: the components.
    Components,
    /// Step 7: the weight maps.
    ResolveWeights,
}

/// Called before each [`Stage`] with the diagnostics so far; `false` stops the checks there
/// ([`ModelCheck::stopped`]), for a cancelled load.
pub type StageHook<'a> = &'a dyn Fn(Stage, &Diagnostics) -> bool;

/// Options of [`Polyp::check_model`].
#[derive(Clone, Copy)]
pub struct CheckOptions<'a> {
    /// The `@load` values.
    pub load: &'a LoadValues,
    /// Validation or loading.
    pub mode: Mode,
    /// Builds the tokenizer and compiles the chat template (#148, #149), if available.
    pub components: Option<&'a dyn ComponentHook>,
    /// Called before each stage, if set.
    pub on_stage: Option<StageHook<'a>>,
}

impl<'a> CheckOptions<'a> {
    /// Options without a component hook or a stage hook.
    pub fn new(load: &'a LoadValues, mode: Mode) -> CheckOptions<'a> {
        CheckOptions {
            load,
            mode,
            components: None,
            on_stage: None,
        }
    }
}

/// One instantiated graph's summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSummary {
    /// The graph's name.
    pub name: String,
    /// Declared params after expanding.
    pub params: usize,
    /// Nodes in every scope.
    pub nodes: usize,
}

/// The result of checking a definition against a model (§12 steps 3–7).
#[derive(Debug, Clone, Default)]
pub struct ModelCheck {
    /// Every diagnostic, in the order the checks ran.
    pub diagnostics: Diagnostics,
    /// The `match` score (§7.2), `None` if no alternative matches.
    pub score: Option<usize>,
    /// The evaluated hyperparameters, in file order.
    pub hyperparameters: Vec<(String, Val)>,
    /// The instantiated, valid graphs.
    pub graphs: Vec<InstantiatedGraph>,
    /// The pipeline's evaluated values.
    pub pipeline: Option<PipelineValues>,
    /// The resolved weight maps, one per graph with params.
    pub weight_maps: Vec<ResolvedWeightMap>,
    /// Tensors of the model that no rule maps and no pattern ignores.
    pub tensors_unmapped: usize,
    /// Whether [`CheckOptions::on_stage`] stopped the checks before a stage.
    pub stopped: bool,
}

impl ModelCheck {
    /// Summaries of the instantiated graphs.
    pub fn graph_summaries(&self) -> Vec<GraphSummary> {
        self.graphs
            .iter()
            .map(|g| GraphSummary {
                name: g.name.clone(),
                params: g.graph.params.len(),
                nodes: g.node_count,
            })
            .collect()
    }
}

fn header_of(root: &Value) -> Option<Header> {
    match (
        crate::json::get(root, "id"),
        crate::json::get(root, "version"),
    ) {
        (Some(Value::String(id)), Some(Value::String(version))) => Some(Header {
            id: id.clone(),
            version: version.clone(),
        }),
        _ => None,
    }
}

/// Parses one tokenizer component (`{"kind": …, …}`, polyp-format.md §11.2) as a definition's
/// `components.tokenizer` is parsed, with the same limits and diagnostics (pointers from the
/// component's root). For tests and tools that keep a component outside a `.polyp` file.
///
/// # Errors
///
/// The diagnostics, if the text isn't a valid tokenizer component.
pub fn parse_tokenizer_component(bytes: &[u8]) -> Result<TokenizerComponent, Vec<Diagnostic>> {
    let mut out = Diagnostics::default();
    let value = match crate::json::parse(bytes, crate::json::POLYP_LIMITS) {
        Ok(v) => v,
        Err(e) => {
            out.error(Code::InvalidJson, "", e.message().to_string());
            return Err(out.items);
        }
    };
    match parse::convert_tokenizer(&value, "", &mut out) {
        Some(c) if !out.has_errors() => Ok(c),
        _ => Err(out.items),
    }
}

impl Polyp {
    /// Parses and statically validates a definition (§3–§11, §13 without `--weights`), against
    /// this Polypous's version.
    pub fn parse(bytes: &[u8]) -> ParseOutcome {
        Self::parse_for_version(bytes, POLYPOUS_VERSION)
    }

    /// [`Polyp::parse`] with another Polypous version for `requires.polypous` (tests).
    pub fn parse_for_version(bytes: &[u8], polypous_version: &str) -> ParseOutcome {
        let (parsed, mut diagnostics) = parse::parse_definition(bytes);
        let Some((definition, root)) = parsed else {
            // The header, if the JSON parsed far enough.
            let header = crate::json::parse(bytes, crate::json::POLYP_LIMITS)
                .ok()
                .as_ref()
                .and_then(header_of);
            return ParseOutcome {
                polyp: None,
                diagnostics,
                header,
            };
        };
        let header = Some(Header {
            id: definition.id.clone(),
            version: definition.version.clone(),
        });
        let compiled = check::check(&definition, polypous_version, &mut diagnostics);
        let polyp = match (compiled, Version::parse(&definition.version)) {
            (Some(compiled), Ok(version)) if !diagnostics.has_errors() => Some(Arc::new(Polyp {
                definition,
                root,
                compiled,
                version,
                bytes: Arc::from(bytes),
            })),
            _ => None,
        };
        ParseOutcome {
            polyp,
            diagnostics,
            header,
        }
    }

    /// The typed definition.
    pub fn definition(&self) -> &Definition {
        &self.definition
    }

    /// `id`.
    pub fn id(&self) -> &str {
        &self.definition.id
    }

    /// `version`, parsed.
    pub fn version(&self) -> &Version {
        &self.version
    }

    /// `name`.
    pub fn name(&self) -> &str {
        &self.definition.name
    }

    /// The file's bytes as given.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The pipeline's task.
    pub fn task(&self) -> Task {
        self.definition.pipeline.task
    }

    /// The `match` score for a model (§7.2), `None` if no alternative matches.
    pub fn match_score(&self, source: &ModelSource) -> Option<usize> {
        hyper::match_score(&self.definition, source)
    }

    /// Checks the definition against a model (§12 steps 3–7; steps 1 and 2 are the caller's). A
    /// failing step stops the steps after it; [`Mode::Validate`] reports every failure within a
    /// step and every graph, [`Mode::Load`] the pipeline's graph only.
    pub fn check_model(&self, source: &ModelSource, options: &CheckOptions<'_>) -> ModelCheck {
        let mut r = ModelCheck {
            score: self.match_score(source),
            ..ModelCheck::default()
        };
        let out = &mut r.diagnostics;
        let validate = options.mode == Mode::Validate;
        if validate && r.score.is_none() {
            out.push(Diagnostic::warning(
                Code::NotMatched,
                "/match",
                format!(
                    "the definition's `match` doesn't select this `{}` model{}; checking it anyway",
                    source.kind().as_str(),
                    describe_model(source)
                ),
            ));
        }
        // The definition's own checks that need the component hook (its chat templates compile);
        // `validate` runs them once after parsing, before it checks a model.
        if !validate
            && let (Some(hook), Some(c)) =
                (options.components, &self.definition.pipeline.components)
        {
            hook.check_definition(c, out);
            if out.has_errors() {
                return r;
            }
        }
        let enter = |stage: Stage, out: &Diagnostics| -> bool {
            options.on_stage.is_none_or(|hook| hook(stage, out))
        };
        // Step 3.
        if !enter(Stage::Hyperparameters, out) {
            r.stopped = true;
            return r;
        }
        let hps = hyper::evaluate(&self.compiled, source, options.load, out);
        r.hyperparameters = hps.ordered.clone();
        if out.has_errors() {
            return r;
        }
        hyper::run_checks(&self.compiled, &hps, source, options.load, validate, out);
        if out.has_errors() {
            return r;
        }
        // Step 4.
        if !enter(Stage::Instantiate, out) {
            r.stopped = true;
            return r;
        }
        let pipeline_graph = self.definition.pipeline.graph.as_str();
        for (name, template) in self.definition.graphs.iter() {
            if !validate && name != pipeline_graph {
                continue;
            }
            if let Some(g) = instantiate::instantiate(
                name,
                &template.0,
                &self.root,
                &hps,
                Some(source),
                options.load,
                out,
            ) {
                r.graphs.push(g);
            }
        }
        if out.has_errors() {
            return r;
        }
        // Step 5.
        let pl = &self.definition.pipeline;
        let values = pipeline::evaluate(pl, &hps, source, options.load, out);
        if pl.task == Task::TextGeneration
            && let Some(g) = r.graphs.iter().find(|g| g.name == pipeline_graph)
        {
            pipeline::check_contract(g, &values, source, options.load, out);
        }
        r.pipeline = Some(values);
        if out.has_errors() {
            return r;
        }
        // Step 6.
        if !enter(Stage::Components, &r.diagnostics) {
            r.stopped = true;
            return r;
        }
        let out = &mut r.diagnostics;
        if let Some(c) = &pl.components {
            pipeline::check_components(c, source, out);
            if !out.has_errors()
                && let Some(hook) = options.components
            {
                hook.check_components(source, c, out);
            }
        }
        if out.has_errors() {
            return r;
        }
        // Step 7.
        if !enter(Stage::ResolveWeights, out) {
            r.stopped = true;
            return r;
        }
        let mut mapped = Mapped::default();
        let mut maps = Vec::new();
        for g in &r.graphs {
            let Some(map) = self.definition.weights.get(&g.name) else {
                continue;
            };
            maps.push((g.name.as_str(), map));
            if let Some(m) = weights::resolve(g, map, &hps, source, options.load, &mut mapped, out)
            {
                r.weight_maps.push(m);
            }
        }
        if !out.has_errors() {
            r.tensors_unmapped = weights::unmapped_tensors(&maps, source, &mapped, out);
        }
        r
    }
}

fn describe_model(source: &ModelSource) -> String {
    let arch = match source.kind() {
        crate::model::SourceKind::Gguf => source
            .gguf_meta("general.architecture")
            .and_then(|v| v.as_str().map(str::to_string)),
        crate::model::SourceKind::Hf => match source.config_path("model_type") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        },
    };
    arch.map(|a| format!(" (`{a}`)")).unwrap_or_default()
}
