//! The typed form of a `.polyp` file (`docs/specs/polyp-format.md` §3–§11), and the source of
//! its JSON Schema (§3.5).
//!
//! The parser ([`crate::parse`]) fills these types from the JSON with a diagnostic for every
//! problem; [`schema_json`] generates `docs/schemas/polyp-v1.schema.json` from them with
//! `schemars`. The schema checks structure (fields, JSON types, enums, simple ranges): template
//! strings and expressions are strings, graph templates are objects, and every semantic rule is the
//! spec's and the checker's job. Field names follow serde's attributes, which `schemars` reads.

use std::borrow::Cow;
use std::collections::BTreeMap;

use polypous_ir::json::Value;
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};

/// An object of the file whose member order matters (hyperparameters, graphs, …): entries in
/// document order.
#[derive(Debug, Clone, PartialEq)]
pub struct Map<T>(pub Vec<(String, T)>);

impl<T> Default for Map<T> {
    fn default() -> Self {
        Map(Vec::new())
    }
}

impl<T> Map<T> {
    /// The entry named `key`.
    pub fn get(&self, key: &str) -> Option<&T> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Entries in document order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &T)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<T: JsonSchema> JsonSchema for Map<T> {
    fn schema_name() -> Cow<'static, str> {
        format!("Map_of_{}", T::schema_name()).into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let item = generator.subschema_for::<T>();
        json_schema!({
            "type": "object",
            "properties": { "_comment": true },
            "additionalProperties": item
        })
    }
}

/// Any JSON value, kept verbatim (`meta`, literal `default`s).
#[derive(Debug, Clone, PartialEq)]
pub struct AnyValue(pub Value);

impl JsonSchema for AnyValue {
    fn schema_name() -> Cow<'static, str> {
        "AnyValue".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!(true)
    }
}

/// A graph template (§9): a Graph IR document with template strings and template fields, typed as
/// an object; instantiation and the Graph IR check the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphTemplate(pub Value);

impl JsonSchema for GraphTemplate {
    fn schema_name() -> Cow<'static, str> {
        "GraphTemplate".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "description": "A Graph IR document (graph-ir.md §2) in which every string outside `meta` is a template string, with the template fields `expand` and `when` on params and `when` and `else` on nodes (polyp-format.md §9).",
            "type": "object"
        })
    }
}

/// `"polypous.polyp"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, JsonSchema)]
pub enum FormatTag {
    /// The only format.
    #[serde(rename = "polypous.polyp")]
    Polyp,
}

/// `format_version`: `1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatVersion;

impl JsonSchema for FormatVersion {
    fn schema_name() -> Cow<'static, str> {
        "FormatVersion".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({ "const": 1 })
    }
}

/// A number field that may also be a whole-string expression (`"${n_layers}"`).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
#[schemars(inline)]
pub enum NumberOrExpr<T> {
    /// A JSON number.
    Literal(T),
    /// A template string (a whole-string expression).
    Expr(String),
}

/// An integer list that may be a whole-string expression of type `int[]`, or a list of integers
/// and whole-string expressions.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
#[schemars(inline)]
pub enum IntsOrExpr {
    /// A JSON array.
    List(Vec<NumberOrExpr<i64>>),
    /// A template string.
    Expr(String),
}

/// A `.polyp` file (§3.2).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(
    deny_unknown_fields,
    title = "Polypous architecture definition (.polyp), format version 1"
)]
pub struct Definition {
    /// Exactly `"polypous.polyp"`.
    pub format: FormatTag,
    /// `1`.
    pub format_version: FormatVersion,
    /// The definition's id (§4.1): two or more segments `[a-z0-9][a-z0-9_-]*` joined by `.`.
    #[schemars(
        length(min = 3, max = 128),
        regex(pattern = r"^[a-z0-9][a-z0-9_-]*(\.[a-z0-9][a-z0-9_-]*)+$")
    )]
    pub id: String,
    /// The definition's semantic version (§4.2).
    #[schemars(regex(
        pattern = r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?$"
    ))]
    pub version: String,
    /// Human-readable name.
    #[schemars(length(min = 1, max = 128))]
    pub name: String,
    /// Description, default `""`.
    #[serde(default)]
    #[schemars(length(max = 4096))]
    pub description: String,
    /// SPDX license expression of the definition file itself.
    #[serde(default)]
    #[schemars(length(min = 1, max = 256))]
    pub license: Option<String>,
    /// Authors.
    #[serde(default)]
    #[schemars(length(max = 32), inner(length(min = 1, max = 256)))]
    pub authors: Vec<String>,
    /// An `https://` or `http://` URL, never fetched.
    #[serde(default)]
    #[schemars(length(max = 1024), regex(pattern = r"^https?://"))]
    pub homepage: Option<String>,
    /// Required Polypous and opset versions (§4.3).
    pub requires: Requires,
    /// Which model sources the definition applies to (§7.1).
    #[serde(rename = "match")]
    #[schemars(length(min = 1, max = 64))]
    pub match_: Vec<MatchAlternative>,
    /// Hyperparameters (§8), by name.
    #[serde(default)]
    #[schemars(extend("maxProperties" = 256))]
    pub hyperparameters: Map<Hyperparameter>,
    /// Conditions a model must meet (§8.5).
    #[serde(default)]
    #[schemars(length(max = 64))]
    pub checks: Vec<Check>,
    /// Graph templates (§9), by name (`[a-z][a-z0-9_]*`).
    #[schemars(extend("minProperties" = 1, "maxProperties" = 16, "propertyNames" = {"pattern": "^([a-z][a-z0-9_]{0,63}|_comment)$"}))]
    pub graphs: Map<GraphTemplate>,
    /// Weight maps (§10), by graph name.
    pub weights: Map<WeightMap>,
    /// The task, its components and defaults (§11).
    pub pipeline: Pipeline,
    /// Opaque, never interpreted.
    #[serde(default)]
    pub meta: Option<AnyValue>,
}

/// `requires` (§4.3).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Requires {
    /// Version requirement on Polypous (§4.2).
    pub polypous: String,
    /// Opset name → version.
    pub opsets: Map<u64>,
}

/// A model source kind (§6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// A GGUF file.
    Gguf,
    /// A Hugging Face model directory.
    Hf,
}

impl SourceKind {
    /// `"gguf"` or `"hf"`.
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::Gguf => "gguf",
            SourceKind::Hf => "hf",
        }
    }
}

/// A `match` alternative (§7.1).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MatchAlternative {
    /// The source kind it applies to.
    pub source: SourceKind,
    /// GGUF metadata conditions (`gguf` only).
    #[serde(default)]
    #[schemars(extend("maxProperties" = 64))]
    pub metadata: Option<Map<MatchValues>>,
    /// `config.json` key path conditions (`hf` only).
    #[serde(default)]
    #[schemars(extend("maxProperties" = 64))]
    pub config: Option<Map<MatchValues>>,
    /// Tensors that must exist.
    #[serde(default)]
    #[schemars(length(max = 64))]
    pub tensors: Option<Vec<String>>,
}

/// One allowed value or 1–64 of them.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
pub enum MatchValues {
    /// One value.
    One(MatchValue),
    /// Several values.
    Many(#[schemars(length(min = 1, max = 64))] Vec<MatchValue>),
}

/// A condition value (§7.1).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
pub enum MatchValue {
    /// A boolean.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A float.
    Float(f64),
    /// A string.
    Str(String),
}

/// A hyperparameter type (§8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, JsonSchema)]
pub enum HyperparameterType {
    /// `int`
    #[serde(rename = "int")]
    Int,
    /// `float`
    #[serde(rename = "float")]
    Float,
    /// `bool`
    #[serde(rename = "bool")]
    Bool,
    /// `string`
    #[serde(rename = "string")]
    String,
    /// `int[]`
    #[serde(rename = "int[]")]
    IntArray,
    /// `float[]`
    #[serde(rename = "float[]")]
    FloatArray,
    /// `string[]`
    #[serde(rename = "string[]")]
    StringArray,
}

/// A hyperparameter entry (§8.1).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Hyperparameter {
    /// The value's type.
    #[serde(rename = "type")]
    pub ty: HyperparameterType,
    /// Model keys per source kind (template strings), tried in order (§8.2).
    #[serde(default)]
    pub from: Option<FromKeys>,
    /// The value when `from` finds nothing: a JSON value of the type, or a template string.
    #[serde(default)]
    pub default: Option<AnyValue>,
    /// A bare expression computing the value.
    #[serde(default)]
    #[schemars(length(max = 4096))]
    pub expr: Option<String>,
}

/// `from` (§8.2).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct FromKeys {
    /// GGUF metadata keys.
    #[serde(default)]
    pub gguf: Option<KeyList>,
    /// `config.json` key paths.
    #[serde(default)]
    pub hf: Option<KeyList>,
}

/// One key or 1–8 keys, each a template string.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
pub enum KeyList {
    /// One key.
    One(#[schemars(length(max = 4096))] String),
    /// Keys tried in order.
    Many(#[schemars(length(min = 1, max = 8), inner(length(max = 4096)))] Vec<String>),
}

/// A check (§8.5).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Check {
    /// A bare `bool` expression that must be true.
    #[schemars(length(max = 4096))]
    pub expr: String,
    /// A template string shown when `expr` is false.
    #[schemars(length(min = 1, max = 4096))]
    pub message: String,
}

/// A graph's weight map (§10).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct WeightMap {
    /// The rules.
    #[schemars(length(max = 4096))]
    pub rules: Vec<WeightRule>,
    /// Tensor name patterns per source kind that the definition knows and doesn't use (§10.5).
    #[serde(default)]
    pub ignore: Option<IgnorePatterns>,
}

/// `ignore` (§10.5).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct IgnorePatterns {
    /// GGUF tensor name patterns.
    #[serde(default)]
    #[schemars(length(max = 256), inner(length(min = 1, max = 256)))]
    pub gguf: Option<Vec<String>>,
    /// HF tensor name patterns.
    #[serde(default)]
    #[schemars(length(max = 256), inner(length(min = 1, max = 256)))]
    pub hf: Option<Vec<String>>,
}

/// A weight rule (§10.1).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct WeightRule {
    /// The graph param name (template string, may contain `{i}` once).
    #[schemars(length(max = 4096))]
    pub param: String,
    /// The GGUF tensor name (template string).
    #[serde(default)]
    #[schemars(length(max = 4096))]
    pub gguf: Option<String>,
    /// The HF tensor name (template string).
    #[serde(default)]
    #[schemars(length(max = 4096))]
    pub hf: Option<String>,
    /// Transforms when loading from GGUF.
    #[serde(default)]
    #[schemars(length(max = 16))]
    pub gguf_transform: Option<Vec<Transform>>,
    /// Transforms when loading from HF.
    #[serde(default)]
    #[schemars(length(max = 16))]
    pub hf_transform: Option<Vec<Transform>>,
    /// A bare `bool` expression; the rule exists only if true.
    #[serde(default)]
    #[schemars(length(max = 4096))]
    pub when: Option<String>,
}

/// A transform (§10.3).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transform {
    /// Part `index` of the tensor split along `dim` into parts of the given sizes.
    Split {
        /// The dim.
        #[schemars(extend("minimum" = 0))]
        dim: NumberOrExpr<i64>,
        /// The part sizes (1–64, each ≥ 1).
        sizes: IntsOrExpr,
        /// The part.
        #[schemars(extend("minimum" = 0))]
        index: NumberOrExpr<i64>,
    },
    /// The same elements with a new shape.
    Reshape {
        /// The new shape (rank 1–6, entries ≥ 1).
        shape: IntsOrExpr,
    },
    /// The matrix transposed.
    Transpose {},
    /// `torch.permute(t, dims)`.
    Permute {
        /// A permutation of `0 … rank − 1`.
        dims: IntsOrExpr,
    },
    /// `x · fl32(factor)`.
    Scale {
        /// Finite and non-zero.
        factor: NumberOrExpr<f64>,
    },
    /// `x + fl32(value)`.
    Add {
        /// Finite.
        value: NumberOrExpr<f64>,
    },
}

/// The pipeline's task (§11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, JsonSchema)]
pub enum Task {
    /// `text-generation`.
    #[serde(rename = "text-generation")]
    TextGeneration,
    /// `graph`.
    #[serde(rename = "graph")]
    Graph,
}

impl Task {
    /// The task's name.
    pub fn as_str(self) -> &'static str {
        match self {
            Task::TextGeneration => "text-generation",
            Task::Graph => "graph",
        }
    }
}

/// `pipeline` (§11).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Pipeline {
    /// The task.
    pub task: Task,
    /// The graph the task runs.
    pub graph: String,
    /// The graph's interface (`text-generation`).
    #[serde(default)]
    pub io: Option<Io>,
    /// The context length (`text-generation`).
    #[serde(default)]
    pub context: Option<Context>,
    /// The components (`text-generation`).
    #[serde(default)]
    pub components: Option<Components>,
    /// Request defaults (`text-generation`).
    #[serde(default)]
    pub defaults: Option<Defaults>,
}

/// `io` (§11.2): graph input and output names (template strings).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Io {
    /// The token ids input.
    pub tokens: String,
    /// The `past` input.
    pub past: String,
    /// The logits output.
    pub logits: String,
}

/// `context` (§11.2).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Context {
    /// The dim symbol of the KV caches' context length.
    pub dim: String,
    /// The largest context a session may use (≥ 1).
    #[schemars(extend("minimum" = 1))]
    pub limit: NumberOrExpr<i64>,
    /// The context of a session that doesn't choose one (1 … `limit`).
    #[schemars(extend("minimum" = 1))]
    pub default: NumberOrExpr<i64>,
}

/// `components` of `text-generation` (§11.2, pipelines.md §2.3–§2.5).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Components {
    /// The tokenizer.
    pub tokenizer: TokenizerComponent,
    /// The chat template.
    pub chat_template: ChatTemplateComponent,
    /// The sampler.
    pub sampler: SamplerComponent,
}

/// Tokenizer kinds (pipelines.md §2.3).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenizerComponent {
    /// `gguf` for a GGUF source, `hf_json` for an HF directory. The token lists are used only for
    /// a GGUF source.
    Auto(TokenLists),
    /// The GGUF file's `tokenizer.ggml.*` metadata.
    Gguf(TokenLists),
    /// The HF directory's `tokenizer.json`.
    HfJson {},
}

impl TokenizerComponent {
    /// The definition's data for a `gguf` tokenizer (pipelines.md §2.3.6–§2.3.8); empty for
    /// `hf_json`.
    pub fn token_lists(&self) -> &TokenLists {
        static NONE: TokenLists = TokenLists {
            eog_tokens: Vec::new(),
            fim_tokens: FimTokens {
                pre: Vec::new(),
                suf: Vec::new(),
                mid: Vec::new(),
                pad: Vec::new(),
                rep: Vec::new(),
                sep: Vec::new(),
            },
            strip_after_special: None,
            add_bos: None,
            add_eos: None,
            pre_tokenizers: BTreeMap::new(),
        };
        match self {
            TokenizerComponent::Auto(l) | TokenizerComponent::Gguf(l) => l,
            TokenizerComponent::HfJson {} => &NONE,
        }
    }
}

/// The definition's data for a `gguf` tokenizer: the token lists (pipelines.md §2.3.6; token
/// texts, taken verbatim, not template strings, each 1–4,096 bytes, at most 64 per list), the BOS
/// and EOS defaults (§2.3.7) and the pre-tokenizer patterns (§2.3.8).
#[derive(Debug, Clone, PartialEq, Default, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TokenLists {
    /// Texts of end-of-generation tokens; each one that is a token joins the EOG set and becomes a
    /// control token.
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub eog_tokens: Vec<String>,
    /// The FIM groups, each used only when its metadata key is absent or ignored.
    #[serde(default)]
    pub fim_tokens: FimTokens,
    /// The whitespace strip after special tokens (§2.3.1 step 1); absent or null: off.
    #[serde(default)]
    pub strip_after_special: Option<StripAfterSpecial>,
    /// Whether `encode` adds BOS when the file has no `tokenizer.ggml.add_bos_token` (and, for a
    /// byte-level BPE (`gpt2`) tokenizer, its `pre_tokenizers` entry sets no `add_bos`); null: not
    /// given.
    #[serde(default)]
    pub add_bos: Option<bool>,
    /// Whether `encode` adds EOS when the file has no `tokenizer.ggml.add_eos_token`; null: not
    /// given.
    #[serde(default)]
    pub add_eos: Option<bool>,
    /// The pre-tokenizer of a byte-level BPE (`gpt2`) tokenizer, by `tokenizer.ggml.pre` value
    /// (keys 1–256 bytes, at most 64 entries).
    #[serde(default)]
    pub pre_tokenizers: BTreeMap<String, PreTokenizerEntry>,
}

/// A `pre_tokenizers` entry (pipelines.md §2.3.8).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreTokenizerEntry {
    /// The split pattern, in the language of pipelines.md §2.3.9, taken verbatim (1–4,096 bytes).
    #[schemars(length(min = 1, max = 4096))]
    pub pattern: String,
    /// The BPE model's `ignore_merges`.
    pub ignore_merges: bool,
    /// Whether `encode` adds BOS when the file has no `tokenizer.ggml.add_bos_token`; null: the
    /// component's `add_bos`.
    #[serde(default)]
    pub add_bos: Option<bool>,
}

/// The FIM groups (pipelines.md §2.3.6), named after `tokenizer.ggml.fim_<group>_token_id`: the
/// token of a group's first text that is a token. `pre`, `suf`, `mid` become control tokens;
/// `pad`, `rep`, `sep` control and end-of-generation tokens.
#[derive(Debug, Clone, PartialEq, Default, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FimTokens {
    /// Prefix.
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub pre: Vec<String>,
    /// Suffix.
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub suf: Vec<String>,
    /// Middle.
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub mid: Vec<String>,
    /// Pad (also end of generation).
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub pad: Vec<String>,
    /// Repository (also end of generation).
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub rep: Vec<String>,
    /// File separator (also end of generation).
    #[serde(default)]
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub sep: Vec<String>,
}

impl FimTokens {
    /// The groups with their names, in the order `pre`, `suf`, `mid`, `pad`, `rep`, `sep`.
    pub fn groups(&self) -> [(&'static str, &[String]); 6] {
        [
            ("pre", &self.pre),
            ("suf", &self.suf),
            ("mid", &self.mid),
            ("pad", &self.pad),
            ("rep", &self.rep),
            ("sep", &self.sep),
        ]
    }
}

/// `strip_after_special` (pipelines.md §2.3.6): every special token except these removes the
/// whitespace at the start of the raw fragment after it.
#[derive(Debug, Clone, PartialEq, Default, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StripAfterSpecial {
    /// Texts of the special tokens that keep the whitespace after them (may be empty).
    #[schemars(length(max = 64), inner(length(min = 1, max = 4096)))]
    pub except: Vec<String>,
}

/// Chat template kinds (pipelines.md §2.4).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatTemplateComponent {
    /// The model's own template, else the fallback.
    FromModel {
        /// The family's own template for a model without a usable one, or null.
        #[serde(default)]
        fallback: Option<ChatTemplateFallback>,
    },
    /// Jinja text, taken verbatim (not a template string).
    Inline {
        /// The template, ≤ 256 KiB.
        #[schemars(length(max = 262144))]
        template: String,
    },
}

/// The fallback of a `from_model` chat template (pipelines.md §2.4): Jinja text, taken verbatim.
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatTemplateFallback {
    /// The template, ≤ 256 KiB.
    #[schemars(length(max = 262144))]
    pub template: String,
}

/// Sampler kinds (pipelines.md §2.5).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SamplerComponent {
    /// llama.cpp's default chain.
    Standard {},
    /// The penalized argmax.
    Greedy {},
}

/// `max_tokens`: an integer, a whole-string expression, or null (no limit).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[serde(untagged)]
pub enum NullableInt {
    /// No limit.
    Null(()),
    /// A value.
    Value(NumberOrExpr<i64>),
}

/// Request defaults (§11.2, pipelines.md §2.1).
#[derive(Debug, Clone, PartialEq, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Defaults {
    /// 1–1,048,576 or null.
    #[serde(default)]
    #[schemars(extend("minimum" = 1, "maximum" = 1048576))]
    pub max_tokens: Option<NullableInt>,
    /// Exactly 0, or 1e-6–100.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "maximum" = 100))]
    pub temperature: Option<NumberOrExpr<f64>>,
    /// 0–1,048,576.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "maximum" = 1048576))]
    pub top_k: Option<NumberOrExpr<i64>>,
    /// 0–1.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "maximum" = 1))]
    pub top_p: Option<NumberOrExpr<f64>>,
    /// 0–1.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "maximum" = 1))]
    pub min_p: Option<NumberOrExpr<f64>>,
    /// > 0, ≤ 100.
    #[serde(default)]
    #[schemars(extend("exclusiveMinimum" = 0, "maximum" = 100))]
    pub repeat_penalty: Option<NumberOrExpr<f64>>,
    /// 0–1,048,576.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "maximum" = 1048576))]
    pub repeat_last_n: Option<NumberOrExpr<i64>>,
}

/// The JSON Schema of the format (§3.5), as committed in `docs/schemas/polyp-v1.schema.json`:
/// draft 2020-12, pretty-printed, with a final newline. Every object also accepts `_comment`
/// (§3.1).
pub fn schema_json() -> String {
    let generator = schemars::generate::SchemaSettings::draft2020_12()
        .for_deserialize()
        .with_transform(AllowComments)
        .into_generator();
    let mut schema = generator.into_root_schema_for::<Definition>();
    // `max_tokens` is the one field where JSON null is a value (no limit); the transform removed
    // the null schemas that `Option` fields get (absent is not null in this format).
    if let Some(field) = schema.pointer_mut("/$defs/Defaults/properties/max_tokens") {
        *field = serde_json::json!({
            "description": "1–1,048,576, a whole-string expression, or null (no limit).",
            "anyOf": [
                { "type": "integer", "minimum": 1, "maximum": 1_048_576 },
                { "type": "string" },
                { "type": "null" }
            ]
        });
    }
    // `strip_after_special` may also be null (off, pipelines.md §2.3.6).
    for variant in 0..2 {
        let pointer =
            format!("/$defs/TokenizerComponent/oneOf/{variant}/properties/strip_after_special");
        if let Some(field) = schema.pointer_mut(&pointer) {
            *field = serde_json::json!({
                "description": "The whitespace strip after special tokens (pipelines.md §2.3.6); absent or null: off.",
                "anyOf": [
                    { "$ref": "#/$defs/StripAfterSpecial" },
                    { "type": "null" }
                ]
            });
        }
        // `pre_tokenizers`: at most 64 entries, keys 1–256 bytes (pipelines.md §2.3.8).
        let pointer =
            format!("/$defs/TokenizerComponent/oneOf/{variant}/properties/pre_tokenizers");
        if let Some(serde_json::Value::Object(f)) = schema.pointer_mut(&pointer) {
            f.insert("maxProperties".into(), 64.into());
            f.insert(
                "propertyNames".into(),
                serde_json::json!({ "minLength": 1, "maxLength": 256 }),
            );
        }
        // `add_bos` and `add_eos` may be null too (not given, pipelines.md §2.3.7).
        for field in ["add_bos", "add_eos"] {
            let pointer = format!("/$defs/TokenizerComponent/oneOf/{variant}/properties/{field}");
            if let Some(serde_json::Value::Object(f)) = schema.pointer_mut(&pointer) {
                f.insert("type".into(), serde_json::json!(["boolean", "null"]));
            }
        }
    }
    // An entry's `add_bos` may be null (the component's applies, pipelines.md §2.3.8), and so may
    // a chat template's `fallback` (none, §2.4).
    if let Some(serde_json::Value::Object(f)) =
        schema.pointer_mut("/$defs/PreTokenizerEntry/properties/add_bos")
    {
        f.insert("type".into(), serde_json::json!(["boolean", "null"]));
    }
    if let Some(field) =
        schema.pointer_mut("/$defs/ChatTemplateComponent/oneOf/0/properties/fallback")
    {
        *field = serde_json::json!({
            "description": "The family's own template for a model without a usable one, or null.",
            "anyOf": [
                { "$ref": "#/$defs/ChatTemplateFallback" },
                { "type": "null" }
            ]
        });
    }
    if let Some(defs) = schema.get_mut("$defs").and_then(|d| d.as_object_mut()) {
        defs.remove("NullableInt");
    }
    schema.insert(
        "$id".into(),
        "https://github.com/Jannik0/Polypous/blob/main/docs/schemas/polyp-v1.schema.json".into(),
    );
    // Pretty JSON of a `serde_json::Value`: serializing can't fail.
    let mut text = serde_json::to_string_pretty(&schema).unwrap_or_default();
    text.push('\n');
    text
}

/// Adds `_comment` (any value) to every object schema with fixed properties (§3.1: `_comment`
/// fields may appear in every object and are removed before anything else is checked), and
/// removes the `null` that `schemars` allows for `Option` fields (an optional field is absent, not
/// null, in this format).
#[derive(Clone)]
struct AllowComments;

impl schemars::transform::Transform for AllowComments {
    fn transform(&mut self, schema: &mut Schema) {
        if let Some(obj) = schema.as_object_mut() {
            if let Some(serde_json::Value::Object(props)) = obj.get_mut("properties") {
                props.insert("_comment".into(), serde_json::Value::Bool(true));
            }
            if obj.get("default") == Some(&serde_json::Value::Null) {
                obj.remove("default");
            }
            if let Some(serde_json::Value::Array(types)) = obj.get_mut("type") {
                types.retain(|t| t != "null");
                if types.len() == 1 {
                    let only = types[0].clone();
                    obj.insert("type".into(), only);
                }
            }
            for key in ["anyOf", "oneOf"] {
                if let Some(serde_json::Value::Array(items)) = obj.get_mut(key) {
                    items.retain(|s| s.get("type").and_then(|t| t.as_str()) != Some("null"));
                    if items.len() == 1 {
                        let only = items.remove(0);
                        obj.remove(key);
                        if let serde_json::Value::Object(inner) = only {
                            for (k, v) in inner {
                                obj.entry(k).or_insert(v);
                            }
                        }
                    }
                }
            }
        }
        schemars::transform::transform_subschemas(self, schema);
    }
}
