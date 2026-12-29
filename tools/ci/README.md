# CI helper scripts

Used by the workflows in [`.github/workflows/`](../../.github/workflows/). See
[docs/testing-strategy.md §5](../../docs/testing-strategy.md#5-ci). Python 3, standard library only,
so they run on every runner without setup. The first two read `cargo metadata --format-version 1`.

| Script | Purpose |
|---|---|
| `check_dependency_boundary.py` | Fails if a crate other than `polypous-backend`/`polypous-quant` depends on `burn*`/`cubecl*` ([ADR-0007](../../docs/adr/0007-burn-version-pinning.md)), or if `polypous-ir`/`-formats`/`-polyp` have a GPU dependency (`burn*`, `cubecl*`, `wgpu*`, `cudarc*`, `ash`, `vulkan*`, `metal*`), directly or transitively. |
| `backend_feature.py FEATURE [--package PKG]` | Prints `available=…` and `args=--features PKG/FEATURE` (`PKG` defaults to `polypous-backend`) for `$GITHUB_OUTPUT`, so a job falls back to the default features, with a warning, if the feature is missing. The lavapipe and macOS jobs use `--package polypous-cli`, whose `vulkan`/`metal` feature reaches every crate's GPU tests. |
| `check_fixtures.py` | Fails if a fixture in `fixtures/small/` is 1 MiB or more, the directory is 50 MiB or more, or a sidecar (op, gradient, model, initial-value, training-mode model, training component or quant case) doesn't follow its schema or its safetensors header, or a GGUF test file's expectation doesn't follow its schema or disagrees with the reference reader of `tools/reference/ggmllib.py` ([testing-strategy §3](../../docs/testing-strategy.md#3-reference-fixtures), §3.12). Helpers in `tools/reference/fixturelib.py` and `ggmllib.py`. |
| `check_pr_text.py` | Reads `PR_TITLE`/`PR_BODY` and fails on a link, reference or `@` mention outside Polypous, or on a session link or trailer (`claude.ai/code` outside a harness footer, `Claude-Session`). The harness footers in `HARNESS_FOOTERS` are the only outside links allowed; attribution is otherwise free ([development-workflow §5](../../docs/development-workflow.md#5-branches-and-commits)). Used by `pr-text.yml`. |

```bash
python3 tools/ci/check_dependency_boundary.py                       # check the workspace
python3 -m unittest discover -s tools/ci -p 'test_*.py' -v          # test the checks
python3 tools/ci/check_fixtures.py                                  # fixture size budget and schema
```

`test_backend_feature.py` runs `backend_feature.py` on small inline metadata. The dependency
boundary tests run the check against `fixtures/workspace-clean.json` (trimmed `cargo metadata` of
the skeleton workspace) with deliberate violations injected.
