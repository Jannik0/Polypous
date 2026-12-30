//! The deadline on blocking device waits (placement.md §1, "Devices that stop responding";
//! public-api.md §1.2 `EngineConfig::device_timeout_ms`; #241), on the CPU so that it runs in
//! normal CI on every OS: the backend's test-only hang (`polypous-backend` `test-fault-injection`,
//! `device::hang_waits`) makes the next wait on the CPU never finish, as a read on a lost GPU
//! does. The call ends with `Backend` naming the device after the configured deadline, and the
//! device is refused from then on without a new wait.
//!
//! Its own test binary, with one test: the device it marks as not responding stays so for the
//! rest of the process.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::time::{Duration, Instant};

use polypous::{
    CancellationToken, Dtype, Engine, EngineConfig, ErrorKind, Graph, GraphLoadOptions, Model,
    NamedTensor, TensorData,
};
use serde_json::json;

/// An engine with only the CPU, from a probe report (no probe runs), and a 300 ms deadline.
fn cpu_engine() -> Engine {
    let cpu = json!({
        "id": {"backend": "cpu"}, "backend": "cpu", "name": "test cpu", "vendor": null,
        "driver": null, "kind": "cpu", "dedicated_memory": null, "free_memory": null,
        "unified_memory": true,
        "identity": { "pci_bus_id": null, "luid": null, "registry_id": null },
        "capabilities": { "f16": true, "bf16": true, "subgroup_size_min": null,
            "subgroup_size_max": null, "max_buffer_size": null, "max_shared_memory": null,
            "compute_units": null },
        "status": {"state": "available", "isolated": true}, "physical_gpu": null, "primary": false
    });
    let config = json!({
        "probe_report": { "devices": [cpu], "isolated": true },
        "device_timeout_ms": 300
    });
    Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap()
}

fn relu_graph() -> Graph {
    Graph::from_json(
        r#"{"format": "polypous.graph", "format_version": 1, "opsets": {"nn": 1},
            "inputs": [{"name": "x", "dtype": "float", "shape": [2]}],
            "outputs": [{"name": "y", "value": "act"}],
            "nodes": [{"id": "act", "op": "nn.relu", "inputs": {"x": "x"}}]}"#,
    )
    .unwrap()
}

fn input() -> Vec<NamedTensor> {
    let bytes = [-1.0f32, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    vec![NamedTensor::new(
        "x",
        TensorData::new(Dtype::F32, vec![2], bytes).unwrap(),
    )]
}

fn run(model: &Model) -> Result<Vec<u8>, polypous::Error> {
    let out = model.run(input(), vec![], &CancellationToken::new())?;
    Ok(out.outputs[0].tensor.bytes.clone())
}

#[test]
fn a_wait_that_never_finishes_ends_with_backend_and_the_device_is_refused() {
    let engine = cpu_engine();
    assert_eq!(engine.config().device_timeout_ms, 300);
    let model = engine
        .load_graph(
            &relu_graph(),
            GraphLoadOptions::default(),
            &CancellationToken::new(),
        )
        .unwrap();
    let expected: Vec<u8> = [0.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(run(&model).unwrap(), expected);

    // The output's read hangs, as on a lost device.
    polypous_backend::device::hang_waits(polypous_backend::device::DeviceId::Cpu, 0, 1);
    let started = Instant::now();
    let err = run(&model).unwrap_err();
    let took = started.elapsed();
    eprintln!("{took:?}: {err:?}");
    assert_eq!(err.kind, ErrorKind::Backend, "{err:?}");
    assert_eq!(err.context.device.as_deref(), Some("cpu"), "{err:?}");
    assert!(err.message.contains("not responding"), "{}", err.message);
    assert!(
        err.message.contains("did not finish within 0.3 s"),
        "{}",
        err.message
    );
    assert!(
        err.message.contains("may have been lost"),
        "{}",
        err.message
    );
    assert!(took >= Duration::from_millis(300), "{took:?}");
    assert!(took < Duration::from_secs(30), "{took:?}");

    // Refused from then on, at once: the model's calls and a new load on the device.
    let started = Instant::now();
    let again = run(&model).unwrap_err();
    assert_eq!(again.kind, ErrorKind::BackendUnavailable, "{again:?}");
    assert_eq!(again.context.device.as_deref(), Some("cpu"), "{again:?}");
    assert!(
        again.message.contains("stopped responding"),
        "{}",
        again.message
    );
    let load = engine
        .load_graph(
            &relu_graph(),
            GraphLoadOptions::default(),
            &CancellationToken::new(),
        )
        .err()
        .unwrap();
    assert_eq!(load.kind, ErrorKind::BackendUnavailable, "{load:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
    // Closing never waits on it.
    model.close();
}
