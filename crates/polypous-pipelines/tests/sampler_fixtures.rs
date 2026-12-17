//! The sampler against its fixtures (`docs/testing-strategy.md` §3.15, pipelines.md §2.5, §2.9):
//! every run of every `fixtures/small/sampler/<case>.json` with its `.safetensors` logits chooses
//! exactly the expected id, or fails with `Internal` (pipelines.md §2.8) where the run expects
//! it. There is no tolerance.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};

use polypous_formats::safetensors::SafetensorsFile;
use polypous_pipelines::sampler::{SamplerKind, SamplerParams, sample};
use polypous_pipelines::{PipelineError, PipelineErrorKind};
use serde_json::Value;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/sampler")
}

fn logits(case: &str) -> Vec<f32> {
    let file = SafetensorsFile::open(dir().join(format!("{case}.safetensors"))).unwrap();
    let view = file.tensor("logits").unwrap();
    assert_eq!(view.info().dtype().name(), "F32", "{case}");
    view.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn every_run_of_every_case_chooses_the_expected_id() {
    let mut cases: Vec<PathBuf> = std::fs::read_dir(dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.extension().is_some_and(|e| e == "json")
                && p.file_stem().is_some_and(|s| s != "validation")
        })
        .collect();
    cases.sort();
    // testing-strategy.md §3.15: 15 fixtures, `validation.json` and these 14 cases.
    assert_eq!(cases.len(), 14);
    let (mut runs, mut errors) = (0, 0);
    for path in cases {
        let doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let case = doc["case"].as_str().unwrap().to_string();
        assert_eq!(doc["schema_version"], 1, "{case}");
        assert_eq!(doc["kind"], "sampler", "{case}");
        let n_vocab = u32::try_from(doc["n_vocab"].as_u64().unwrap()).unwrap();
        let l = logits(&case);
        assert_eq!(l.len(), n_vocab as usize, "{case}");
        let tokens: Vec<u32> = doc["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
            .collect();
        for run in doc["runs"].as_array().unwrap() {
            let name = run["name"].as_str().unwrap();
            let p = &run["params"];
            let int = |k: &str| u32::try_from(p[k].as_u64().unwrap()).unwrap();
            let params = SamplerParams {
                temperature: p["temperature"].as_f64().unwrap(),
                top_k: int("top_k"),
                top_p: p["top_p"].as_f64().unwrap(),
                min_p: p["min_p"].as_f64().unwrap(),
                repeat_penalty: p["repeat_penalty"].as_f64().unwrap(),
                repeat_last_n: int("repeat_last_n"),
            };
            let kind = match run["sampler"].as_str().unwrap() {
                "standard" => SamplerKind::Standard,
                "greedy" => SamplerKind::Greedy,
                other => panic!("{case}/{name}: unknown sampler {other}"),
            };
            let seed = run["seed"].as_u64().unwrap();
            let step = run["step"].as_u64().unwrap();
            let got = sample(&l, n_vocab, &tokens, &params, kind, seed, step)
                .map_err(|e| PipelineError::from_sample(e, step));
            match (&run["expect"]["id"], &run["expect"]["error"]) {
                (Value::Number(id), Value::Null) => {
                    let id = u32::try_from(id.as_u64().unwrap()).unwrap();
                    assert_eq!(got, Ok(id), "{case}/{name}");
                }
                (Value::Null, Value::String(e)) => {
                    assert_eq!(e, "Internal", "{case}/{name}");
                    let err = got.expect_err(&format!("{case}/{name}: expected an error"));
                    assert_eq!(err.kind(), PipelineErrorKind::Internal, "{case}/{name}");
                    assert!(
                        err.details().is_some_and(|d| d.contains("step")),
                        "{case}/{name}: {err}"
                    );
                    errors += 1;
                }
                other => panic!("{case}/{name}: unexpected expect {other:?}"),
            }
            runs += 1;
        }
    }
    eprintln!("{runs} runs, {errors} of them errors");
    assert_eq!(runs, 181, "testing-strategy.md §3.15: 181 runs");
}
