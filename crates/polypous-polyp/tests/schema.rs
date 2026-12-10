//! The committed JSON Schema (`docs/schemas/polyp-v1.schema.json`) is the one the Rust types
//! generate (polyp-format.md §3.5). Regenerate it with
//! `POLYPOUS_UPDATE_SCHEMA=1 cargo test -p polypous-polyp --test schema`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::PathBuf;

fn schema_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/schemas/polyp-v1.schema.json")
}

#[test]
fn committed_schema_is_current() {
    let generated = polypous_polyp::model::schema_json();
    let path = schema_path();
    if std::env::var_os("POLYPOUS_UPDATE_SCHEMA").is_some() {
        std::fs::write(&path, &generated).expect("write the schema");
        return;
    }
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        committed == generated,
        "docs/schemas/polyp-v1.schema.json is stale: regenerate it with \
         `POLYPOUS_UPDATE_SCHEMA=1 cargo test -p polypous-polyp --test schema`"
    );
}

#[test]
fn schema_is_draft_2020_12_with_every_section() {
    let schema: serde_json::Value =
        serde_json::from_str(&polypous_polyp::model::schema_json()).expect("valid JSON");
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    let props = schema["properties"].as_object().expect("properties");
    for field in [
        "format",
        "format_version",
        "id",
        "version",
        "name",
        "description",
        "license",
        "authors",
        "homepage",
        "requires",
        "match",
        "hyperparameters",
        "checks",
        "graphs",
        "weights",
        "pipeline",
        "meta",
        "_comment",
    ] {
        assert!(props.contains_key(field), "{field}");
    }
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["$defs"]["Transform"]["oneOf"]
            .as_array()
            .map(Vec::len),
        Some(6)
    );
}
