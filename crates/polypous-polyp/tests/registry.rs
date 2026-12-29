//! The registry's rules (polyp-format.md §7.3): one definition per id, replacement by a higher
//! version, skips, all-or-nothing registration, directories.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::*;
use polypous_polyp::registry::{Origin, RegisterError, Registry};
use serde_json::json;

fn with_version(version: &str) -> String {
    let mut v = def();
    set(&mut v, "/version", json!(version));
    v.to_string()
}

#[test]
fn a_higher_version_replaces_a_lower_one_is_skipped() {
    let mut r = Registry::new();
    let first = r.register_json(&with_version("1.0.0")).unwrap();
    assert_eq!(first.registered.len(), 1);
    assert_eq!(first.registered[0].replaced, None);
    let newer = r.register_json(&with_version("1.1.0")).unwrap();
    assert_eq!(newer.registered[0].replaced.as_deref(), Some("1.0.0"));
    let older = r.register_json(&with_version("1.0.5")).unwrap();
    assert!(older.registered.is_empty());
    assert!(
        older.skipped[0].reason.contains("1.1.0"),
        "{:?}",
        older.skipped
    );
    // The same file again: skipped silently (no warning), with its reason.
    let same = r.register_json(&with_version("1.1.0")).unwrap();
    assert_eq!(
        same.skipped[0].reason,
        "the same file is already registered"
    );
    // A pre-release is lower than its release.
    let pre = r.register_json(&with_version("1.1.0-rc.1")).unwrap();
    assert!(pre.registered.is_empty());
    let entries: Vec<_> = r
        .entries()
        .map(|e| (e.polyp.id().to_string(), e.polyp.version().to_string()))
        .collect();
    assert_eq!(entries, [("test.min".to_string(), "1.1.0".to_string())]);
}

#[test]
fn a_directory_registers_its_polyp_files_all_or_nothing() {
    let dir = temp_dir("registry-dir");
    std::fs::write(dir.join("b.polyp"), with_version("2.0.0")).unwrap();
    std::fs::write(dir.join("a.polyp"), with_version("1.0.0")).unwrap();
    std::fs::write(dir.join("notes.txt"), "not a definition").unwrap();
    std::fs::create_dir_all(dir.join("sub.polyp")).unwrap();
    let mut r = Registry::new();
    let reg = r.register_path(&dir).unwrap();
    // The higher version of the call wins; the other is skipped.
    assert_eq!(reg.registered.len(), 1);
    assert_eq!(reg.registered[0].version, "2.0.0");
    assert_eq!(
        reg.registered[0].file.as_deref(),
        Some(dir.join("b.polyp").as_path())
    );
    assert_eq!(reg.skipped[0].version, "1.0.0");
    assert!(
        matches!(&r.get("test.min").unwrap().origin, Origin::Registered(Some(p)) if p.ends_with("b.polyp"))
    );
    // An invalid file: nothing of the call is registered.
    std::fs::write(dir.join("c.polyp"), "{").unwrap();
    let mut other = def();
    set(&mut other, "/id", json!("test.other"));
    std::fs::write(dir.join("d.polyp"), other.to_string()).unwrap();
    let mut r2 = Registry::new();
    match r2.register_path(&dir) {
        Err(RegisterError::Invalid { file, diagnostics }) => {
            assert!(file.unwrap().ends_with("c.polyp"));
            assert_code(&diagnostics, "invalid_json", "");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(r2.entries().count(), 0);
    // A missing path is an I/O error.
    assert!(matches!(
        r2.register_path(&dir.join("nope.polyp")),
        Err(RegisterError::Io { .. })
    ));
}

#[test]
fn builtins_are_validated_and_can_be_replaced() {
    let mut v = def();
    set(&mut v, "/id", json!("polypous.min"));
    let text = v.to_string();
    let r = Registry::with_builtins(&[("min.polyp", text.as_bytes())]).unwrap();
    assert_eq!(r.get("polypous.min").unwrap().origin, Origin::Builtin);
    assert!(matches!(
        Registry::with_builtins(&[("bad.polyp", b"{}")]),
        Err(RegisterError::Invalid { .. })
    ));
}

/// A `polypous.` id stays registrable after a file replaced its built-in (§4.1: a built-in with
/// that id exists), and only with a higher version (§7.3).
#[test]
fn a_replaced_builtin_can_be_replaced_again() {
    let mut v = def();
    set(&mut v, "/id", json!("polypous.min"));
    let mut r = Registry::with_builtins(&[("min.polyp", v.to_string().as_bytes())]).unwrap();
    set(&mut v, "/version", json!("1.1.0"));
    assert_eq!(r.register_json(&v.to_string()).unwrap().registered.len(), 1);
    set(&mut v, "/version", json!("1.2.0"));
    let again = r.register_json(&v.to_string()).unwrap();
    assert_eq!(again.registered[0].replaced.as_deref(), Some("1.1.0"));
    set(&mut v, "/version", json!("1.0.0"));
    assert_eq!(r.register_json(&v.to_string()).unwrap().skipped.len(), 1);
    set(&mut v, "/id", json!("polypous.other"));
    assert!(matches!(
        r.register_json(&v.to_string()),
        Err(RegisterError::Invalid { .. })
    ));
}

/// The definitions of `polyps/` must validate, and every one is a built-in (§7.3, §13).
#[test]
fn every_file_of_polyps_validates_and_is_built_in() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../polyps");
    let mut names = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|x| x == "polyp") {
            let bytes = std::fs::read(&path).unwrap();
            let o = polypous_polyp::polyp::Polyp::parse(&bytes);
            assert!(
                !o.diagnostics.has_errors(),
                "{}:\n{}",
                path.display(),
                o.diagnostics
            );
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            let builtin = polypous_polyp::builtins::BUILTINS
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("{name} is not in BUILTINS"));
            assert_eq!(builtin.1, bytes.as_slice(), "{name}");
            let p = o.polyp.unwrap();
            assert_eq!(
                p.id(),
                format!("polypous.{}", name.trim_end_matches(".polyp"))
            );
            names.push(name);
        }
    }
    names.sort();
    let builtins: Vec<&str> = polypous_polyp::builtins::BUILTINS
        .iter()
        .map(|(n, _)| *n)
        .collect();
    assert_eq!(names, builtins);
    let r = Registry::builtin(None).unwrap();
    let ids: Vec<&str> = r.entries().map(|e| e.polyp.id()).collect();
    assert_eq!(
        ids,
        [
            "polypous.gemma2",
            "polypous.llama",
            "polypous.mistral",
            "polypous.phi3",
            "polypous.qwen2"
        ]
    );
    assert!(r.entries().all(|e| e.origin == Origin::Builtin));
}
