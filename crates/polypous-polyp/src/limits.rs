//! Resource limits for untrusted `.polyp` files, `docs/specs/polyp-format.md` §3.3 (and §5.2,
//! §5.3, §6.2, §7.1, §8.1, §10).
//!
//! Every limit is checked before the memory it protects is allocated (§3.3): the file size before
//! reading, the JSON value count and nesting by a pre-pass over the bytes, counts from a model's
//! metadata before arrays are materialized, and the size of an instantiated graph from the expand
//! counts before expanding.

/// Largest `.polyp` file (16 MiB).
pub const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;
/// Most JSON values (scalars, arrays and objects; object keys don't count) of a `.polyp` file.
pub const MAX_JSON_VALUES: usize = 1_000_000;
/// Deepest JSON nesting of arrays and objects.
pub const MAX_JSON_DEPTH: usize = 128;
/// Longest JSON string (also object keys) without a tighter limit: 256 KiB.
pub const MAX_STRING_BYTES: usize = 256 * 1024;
/// Longest expression string and template string.
pub const MAX_TEMPLATE_BYTES: usize = 4096;
/// Longest inline chat template (pipelines.md §2.4).
pub const MAX_CHAT_TEMPLATE_BYTES: usize = 256 * 1024;
/// Longest expression (§5.2).
pub const MAX_EXPRESSION_BYTES: usize = 4096;
/// Deepest expression syntax tree (§5.2).
pub const MAX_EXPRESSION_DEPTH: usize = 64;
/// Longest string value an expression may produce (§5.3).
pub const MAX_STRING_VALUE_BYTES: usize = 65_536;
/// Most elements of an array value (`int[]`, `float[]`, `string[]`, §5.3, §8.2).
pub const MAX_ARRAY_ELEMENTS: usize = 65_536;
/// Most string bytes of one `string[]` value, all elements together (§3.3, §8.2); each element is
/// at most [`MAX_STRING_VALUE_BYTES`].
pub const MAX_STRING_ARRAY_BYTES: usize = 1024 * 1024;
/// Most `match` alternatives (§7.1).
pub const MAX_MATCH_ALTERNATIVES: usize = 64;
/// Most conditions of one `match` alternative (§7.1).
pub const MAX_MATCH_CONDITIONS: usize = 64;
/// Most allowed values of one `match` condition (§7.1).
pub const MAX_MATCH_VALUES: usize = 64;
/// Most hyperparameters (§8).
pub const MAX_HYPERPARAMETERS: usize = 256;
/// Most `from` keys of one source kind (§8.1).
pub const MAX_FROM_KEYS: usize = 8;
/// Most `checks` (§8.5).
pub const MAX_CHECKS: usize = 64;
/// Most graph templates (§9).
pub const MAX_GRAPHS: usize = 16;
/// Most param entries of a graph template before expanding (§9.2).
pub const MAX_TEMPLATE_PARAMS: usize = 4096;
/// Largest `expand` count (§9.2).
pub const MAX_EXPAND: i64 = 65_536;
/// Most params of one graph after expanding (§9.2).
pub const MAX_EXPANDED_PARAMS: u64 = 1_048_576;
/// Most weight rules of one graph (§10.1).
pub const MAX_WEIGHT_RULES: usize = 4096;
/// Most transforms of one rule (§10.3).
pub const MAX_TRANSFORMS: usize = 16;
/// Most `ignore` patterns per source kind (§10.5).
pub const MAX_IGNORE_PATTERNS: usize = 256;
/// Longest `ignore` pattern (§10.5).
pub const MAX_IGNORE_PATTERN_BYTES: usize = 256;
/// Most `*` in one `ignore` pattern (§10.5).
pub const MAX_IGNORE_STARS: usize = 8;
/// Most sizes of a `split` transform (§10.3).
pub const MAX_SPLIT_SIZES: usize = 64;
/// Largest rank of a `reshape` transform (§10.3).
pub const MAX_RESHAPE_RANK: usize = 6;
/// Most pipeline components (§11).
pub const MAX_COMPONENTS: usize = 16;
/// Most token texts per list of the tokenizer component (§3.3, §11.2; pipelines.md §2.3.6).
pub const MAX_TOKEN_LIST_ITEMS: usize = 64;
/// Longest token text of the tokenizer component, in bytes (§3.3; pipelines.md §2.3.6).
pub const MAX_TOKEN_TEXT_BYTES: usize = 4096;
/// Most `pre_tokenizers` entries of the tokenizer component (§3.3; pipelines.md §2.3.8).
pub const MAX_PRE_TOKENIZERS: usize = 64;
/// Longest `pre_tokenizers` key, in bytes (§3.3; pipelines.md §2.3.8).
pub const MAX_PRE_TOKENIZER_KEY_BYTES: usize = 256;
/// Longest `pre_tokenizers` pattern, in bytes (§3.3; pipelines.md §2.3.8).
pub const MAX_PRE_TOKENIZER_PATTERN_BYTES: usize = 4096;
/// Longest `else` chain (§9.3).
pub const MAX_ELSE_CHAIN: usize = 64;
/// Longest `checks` message after interpolation (§8.5).
pub const MAX_CHECK_MESSAGE_BYTES: usize = 1024;
/// Largest `{i}` index of a weight rule pattern (§10.2).
pub const MAX_RULE_INDEX: u64 = 65_535;
/// Most unmapped tensors named in a warning before the rest is counted (§10.5).
pub const MAX_UNMAPPED_NAMED: usize = 20;

/// Largest `config.json` and other HF JSON files without a tighter limit (§6.2).
pub const MAX_HF_JSON_BYTES: u64 = 1024 * 1024;
/// Largest `tokenizer_config.json` (§6.2).
pub const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
/// Largest `tokenizer.json` (§6.2).
pub const MAX_TOKENIZER_JSON_BYTES: u64 = 64 * 1024 * 1024;
/// Most token ids of a tokenizer (pipelines.md §2.3.1, §2.3.2).
pub const MAX_VOCAB: u64 = 1_048_576;
/// Most files `register_polyp` reads from one directory (§7.3).
pub const MAX_REGISTER_FILES: usize = 1024;
