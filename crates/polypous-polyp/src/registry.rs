//! The definition registry, `docs/specs/polyp-format.md` §7.2 and §7.3.
//!
//! Each `Engine` owns one [`Registry`] (no global state): the built-in definitions of `polyps/`
//! (compiled in by the facade, #150) and the files an app registers. [`Registry::resolve`]
//! chooses a definition for a model by request or by `match`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::limits::{MAX_FILE_BYTES, MAX_REGISTER_FILES};
use crate::pipeline::ComponentHook;
use crate::polyp::Polyp;
use crate::source::ModelSource;

/// Where a registered definition came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A file of `polyps/`, compiled in.
    Builtin,
    /// Registered by the app: a file, or `None` for a string (`register_polyp_json`).
    Registered(Option<PathBuf>),
}

impl Origin {
    /// `"builtin"` or `"registered"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            Origin::Builtin => "builtin",
            Origin::Registered(_) => "registered",
        }
    }

    /// The file, for a registered file.
    pub fn file(&self) -> Option<&Path> {
        match self {
            Origin::Registered(Some(p)) => Some(p),
            _ => None,
        }
    }
}

/// A registered definition.
#[derive(Debug, Clone)]
pub struct Entry {
    /// The definition.
    pub polyp: Arc<Polyp>,
    /// Its origin.
    pub origin: Origin,
}

/// A definition that a registration added (§7.3, public-api.md `PolypRegistration`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registered {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
    /// The file, or `None` for a string.
    pub file: Option<PathBuf>,
    /// The version it replaced, if any.
    pub replaced: Option<String>,
}

/// A definition that a registration skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    /// `id`.
    pub id: String,
    /// `version`.
    pub version: String,
    /// The file, or `None` for a string.
    pub file: Option<PathBuf>,
    /// Why.
    pub reason: String,
}

/// What a registration did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Registration {
    /// Added or replacing definitions.
    pub registered: Vec<Registered>,
    /// Skipped definitions.
    pub skipped: Vec<Skipped>,
}

/// Why a registration failed: nothing was registered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegisterError {
    /// A file or directory can't be read (`Io`).
    Io {
        /// The path.
        path: PathBuf,
        /// What went wrong.
        message: String,
    },
    /// A definition is invalid, or the call is (`InvalidInput`): the file (if any) and every
    /// diagnostic.
    Invalid {
        /// The file, or `None` for a string.
        file: Option<PathBuf>,
        /// The diagnostics.
        diagnostics: Diagnostics,
    },
}

/// The definition chosen for a model (§7.2).
#[derive(Debug, Clone)]
pub struct Selection {
    /// The definition.
    pub polyp: Arc<Polyp>,
    /// Its origin; a file given by request is `Registered(Some(file))` without being registered.
    pub origin: Origin,
    /// The `match` score; `None` when chosen by request.
    pub score: Option<usize>,
}

/// The registry of an engine (§7.3).
#[derive(Debug, Clone, Default)]
pub struct Registry {
    entries: BTreeMap<String, Entry>,
    /// The ids of the built-ins, also after a registered file replaced one (§4.1: a `polypous.`
    /// id is reserved unless a built-in with that id exists).
    builtin_ids: std::collections::BTreeSet<String>,
}

impl Registry {
    /// An empty registry.
    pub fn new() -> Registry {
        Registry::default()
    }

    /// A registry with built-in definitions, each `(file name, contents)`. A built-in that doesn't
    /// validate is a bug (§7.3): its diagnostics are returned.
    ///
    /// # Errors
    ///
    /// [`RegisterError::Invalid`] naming the first invalid built-in.
    pub fn with_builtins(builtins: &[(&str, &[u8])]) -> Result<Registry, RegisterError> {
        Registry::with_builtins_checked(builtins, None)
    }

    /// [`Registry::with_builtins`] with the component hook's definition checks (the chat
    /// templates compile, polyp-format.md §11.2).
    ///
    /// # Errors
    ///
    /// As [`Registry::with_builtins`].
    pub fn with_builtins_checked(
        builtins: &[(&str, &[u8])],
        hook: Option<&dyn ComponentHook>,
    ) -> Result<Registry, RegisterError> {
        let mut registry = Registry::new();
        for (name, bytes) in builtins {
            let polyp =
                parse_checked(bytes, hook).map_err(|diagnostics| RegisterError::Invalid {
                    file: Some(PathBuf::from(name)),
                    diagnostics,
                })?;
            registry.builtin_ids.insert(polyp.id().to_string());
            registry.entries.insert(
                polyp.id().to_string(),
                Entry {
                    polyp,
                    origin: Origin::Builtin,
                },
            );
        }
        Ok(registry)
    }

    /// Every registered definition, sorted by id.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries.values()
    }

    /// The definition registered with `id`.
    pub fn get(&self, id: &str) -> Option<&Entry> {
        self.entries.get(id)
    }

    /// Registers a `.polyp` file, or every `*.polyp` file directly inside a directory (not
    /// recursive, at most 1,024, in byte order of their names). All or nothing (§7.3).
    ///
    /// # Errors
    ///
    /// [`RegisterError::Io`] if a file can't be read; [`RegisterError::Invalid`] if a definition
    /// has an error or the files conflict.
    pub fn register_path(&mut self, path: &Path) -> Result<Registration, RegisterError> {
        self.register_path_checked(path, None)
    }

    /// [`Registry::register_path`] with the component hook's definition checks: a chat template
    /// that doesn't compile is `invalid_component`, and nothing is registered (§7.3, §11.2).
    ///
    /// # Errors
    ///
    /// As [`Registry::register_path`].
    pub fn register_path_checked(
        &mut self,
        path: &Path,
        hook: Option<&dyn ComponentHook>,
    ) -> Result<Registration, RegisterError> {
        let io = |p: &Path, e: std::io::Error| RegisterError::Io {
            path: p.to_path_buf(),
            message: e.to_string(),
        };
        let meta = std::fs::metadata(path).map_err(|e| io(path, e))?;
        let files: Vec<PathBuf> = if meta.is_dir() {
            let mut names = Vec::new();
            for entry in std::fs::read_dir(path).map_err(|e| io(path, e))? {
                let entry = entry.map_err(|e| io(path, e))?;
                let p = entry.path();
                if p.extension().is_some_and(|x| x == "polyp") && p.is_file() {
                    names.push(p);
                    if names.len() > MAX_REGISTER_FILES {
                        let mut d = Diagnostics::default();
                        d.error(
                            Code::TooManyItems,
                            "",
                            format!(
                                "the directory has more than {MAX_REGISTER_FILES} .polyp files"
                            ),
                        );
                        return Err(RegisterError::Invalid {
                            file: Some(path.to_path_buf()),
                            diagnostics: d,
                        });
                    }
                }
            }
            names.sort_by(|a, b| {
                a.as_os_str()
                    .as_encoded_bytes()
                    .cmp(b.as_os_str().as_encoded_bytes())
            });
            names
        } else {
            vec![path.to_path_buf()]
        };
        let mut items = Vec::with_capacity(files.len());
        for f in files {
            items.push((Some(f.clone()), read_capped(&f).map_err(|e| io(&f, e))?));
        }
        self.register(items, hook)
    }

    /// Registers one definition from a string (`register_polyp_json`).
    ///
    /// # Errors
    ///
    /// As [`Registry::register_path`].
    pub fn register_json(&mut self, text: &str) -> Result<Registration, RegisterError> {
        self.register_json_checked(text, None)
    }

    /// [`Registry::register_json`] with the component hook's definition checks.
    ///
    /// # Errors
    ///
    /// As [`Registry::register_path`].
    pub fn register_json_checked(
        &mut self,
        text: &str,
        hook: Option<&dyn ComponentHook>,
    ) -> Result<Registration, RegisterError> {
        self.register(vec![(None, text.as_bytes().to_vec())], hook)
    }

    /// Validates every item first; registers nothing if any fails (§7.3).
    fn register(
        &mut self,
        items: Vec<(Option<PathBuf>, Vec<u8>)>,
        hook: Option<&dyn ComponentHook>,
    ) -> Result<Registration, RegisterError> {
        let mut parsed: Vec<(Option<PathBuf>, Arc<Polyp>)> = Vec::new();
        for (file, bytes) in &items {
            let polyp =
                parse_checked(bytes, hook).map_err(|diagnostics| RegisterError::Invalid {
                    file: file.clone(),
                    diagnostics,
                })?;
            if polyp.id().starts_with("polypous.") && !self.builtin_ids.contains(polyp.id()) {
                let mut d = Diagnostics::default();
                d.error(
                    Code::ReservedId,
                    "/id",
                    format!(
                        "the id prefix `polypous.` is reserved for built-in definitions, and there is no built-in `{}`",
                        polyp.id()
                    ),
                );
                return Err(RegisterError::Invalid {
                    file: file.clone(),
                    diagnostics: d,
                });
            }
            parsed.push((file.clone(), polyp));
        }
        let mut result = Registration::default();
        // Within one call: one definition per id, the highest version.
        let mut chosen: BTreeMap<String, (Option<PathBuf>, Arc<Polyp>)> = BTreeMap::new();
        for (file, polyp) in parsed {
            let id = polyp.id().to_string();
            match chosen.get(&id) {
                None => {
                    chosen.insert(id, (file, polyp));
                }
                Some((other_file, other)) => {
                    if polyp.version() == other.version() {
                        if polyp.bytes() == other.bytes() {
                            continue;
                        }
                        let mut d = Diagnostics::default();
                        d.push(Diagnostic::error(
                            Code::DuplicateDefinition,
                            "/version",
                            format!(
                                "two files define `{id}` {} with different contents: {} and {}",
                                polyp.version(),
                                describe_file(other_file),
                                describe_file(&file)
                            ),
                        ));
                        return Err(RegisterError::Invalid {
                            file,
                            diagnostics: d,
                        });
                    }
                    let (keep, drop) = if polyp.version() > other.version() {
                        ((file, polyp), chosen.remove(&id))
                    } else {
                        (
                            chosen.remove(&id).unwrap_or((file.clone(), polyp.clone())),
                            Some((file, polyp)),
                        )
                    };
                    if let Some((df, dp)) = drop {
                        result.skipped.push(Skipped {
                            id: id.clone(),
                            version: dp.version().to_string(),
                            file: df,
                            reason: format!(
                                "a newer version ({}) is in the same registration",
                                keep.1.version()
                            ),
                        });
                    }
                    chosen.insert(id, keep);
                }
            }
        }
        for (id, (file, polyp)) in chosen {
            let version = polyp.version().to_string();
            match self.entries.get(&id) {
                Some(existing) if polyp.version() > existing.polyp.version() => {
                    let old = existing.polyp.version().to_string();
                    tracing::info!(
                        "{id} {old} ({}) replaced by {version} from {}",
                        describe_origin(&existing.origin),
                        describe_file(&file)
                    );
                    result.registered.push(Registered {
                        id: id.clone(),
                        version,
                        file: file.clone(),
                        replaced: Some(old),
                    });
                    self.entries.insert(
                        id,
                        Entry {
                            polyp,
                            origin: Origin::Registered(file),
                        },
                    );
                }
                Some(existing) => {
                    let same = existing.polyp.bytes() == polyp.bytes();
                    let reason = if same {
                        "the same file is already registered".to_string()
                    } else {
                        tracing::warn!(
                            "{id} {version} from {} skipped: {} {} ({}) is registered",
                            describe_file(&file),
                            id,
                            existing.polyp.version(),
                            describe_origin(&existing.origin)
                        );
                        format!(
                            "version {} ({}) is registered; a definition replaces it only with a higher version",
                            existing.polyp.version(),
                            describe_origin(&existing.origin)
                        )
                    };
                    result.skipped.push(Skipped {
                        id,
                        version,
                        file,
                        reason,
                    });
                }
                None => {
                    result.registered.push(Registered {
                        id: id.clone(),
                        version,
                        file: file.clone(),
                        replaced: None,
                    });
                    self.entries.insert(
                        id,
                        Entry {
                            polyp,
                            origin: Origin::Registered(file),
                        },
                    );
                }
            }
        }
        Ok(result)
    }

    /// Chooses the registered definition for a model by `match` (§7.2 step 2).
    ///
    /// # Errors
    ///
    /// `no_matching_definition` or `ambiguous_definition`.
    pub fn resolve(&self, source: &ModelSource) -> Result<Selection, Diagnostic> {
        let mut best: Vec<(&Entry, usize)> = Vec::new();
        for e in self.entries.values() {
            let Some(score) = e.polyp.match_score(source) else {
                continue;
            };
            match best.first() {
                Some((_, s)) if score < *s => {}
                Some((_, s)) if score == *s => best.push((e, score)),
                _ => best = vec![(e, score)],
            }
        }
        match best.as_slice() {
            [] => {
                let arch = match source.kind() {
                    crate::model::SourceKind::Gguf => {
                        source.gguf_meta("general.architecture").and_then(|v| {
                            v.as_str()
                                .map(|s| format!(" with general.architecture `{s}`"))
                        })
                    }
                    crate::model::SourceKind::Hf => match source.config_path("model_type") {
                        Some(polypous_ir::json::Value::String(s)) => {
                            Some(format!(" with model_type `{s}`"))
                        }
                        _ => None,
                    },
                };
                Err(Diagnostic::error(
                    Code::NoMatchingDefinition,
                    "",
                    format!(
                        "no registered definition matches this `{}` model{}",
                        source.kind().as_str(),
                        arch.unwrap_or_default()
                    ),
                ))
            }
            [(e, score)] => {
                tracing::info!(
                    "definition {} {} ({}) selected, score {score}",
                    e.polyp.id(),
                    e.polyp.version(),
                    describe_origin(&e.origin)
                );
                Ok(Selection {
                    polyp: e.polyp.clone(),
                    origin: e.origin.clone(),
                    score: Some(*score),
                })
            }
            several => {
                let list: Vec<String> = several
                    .iter()
                    .map(|(e, _)| {
                        format!(
                            "{} {} ({})",
                            e.polyp.id(),
                            e.polyp.version(),
                            describe_origin(&e.origin)
                        )
                    })
                    .collect();
                Err(Diagnostic::error(
                    Code::AmbiguousDefinition,
                    "",
                    format!(
                        "several definitions match this model equally well: {}; choose one by id",
                        list.join(", ")
                    ),
                ))
            }
        }
    }

    /// Chooses the definition with `id` (§7.2 step 1).
    ///
    /// # Errors
    ///
    /// `unknown_definition`.
    pub fn resolve_id(&self, id: &str) -> Result<Selection, Diagnostic> {
        self.entries
            .get(id)
            .map(|e| Selection {
                polyp: e.polyp.clone(),
                origin: e.origin.clone(),
                score: None,
            })
            .ok_or_else(|| {
                Diagnostic::error(
                    Code::UnknownDefinition,
                    "",
                    format!("no definition with the id `{id}` is registered"),
                )
            })
    }
}

/// Parses a definition and runs the hook's definition checks; the diagnostics if it has an error.
fn parse_checked(
    bytes: &[u8],
    hook: Option<&dyn ComponentHook>,
) -> Result<Arc<Polyp>, Diagnostics> {
    let outcome = Polyp::parse(bytes);
    let mut diagnostics = outcome.diagnostics;
    let Some(polyp) = outcome.polyp else {
        return Err(diagnostics);
    };
    if let (Some(hook), Some(c)) = (hook, &polyp.definition().pipeline.components) {
        hook.check_definition(c, &mut diagnostics);
        if diagnostics.has_errors() {
            return Err(diagnostics);
        }
    }
    Ok(polyp)
}

/// Reads a file, at most one byte more than the file limit (so a huge file is never read whole;
/// the parser reports `document_too_large`).
pub fn read_capped(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn describe_file(file: &Option<PathBuf>) -> String {
    match file {
        Some(p) => p.display().to_string(),
        None => "a string".into(),
    }
}

fn describe_origin(origin: &Origin) -> String {
    match origin {
        Origin::Builtin => "built-in".into(),
        Origin::Registered(f) => describe_file(f),
    }
}
