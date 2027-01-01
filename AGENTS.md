# AGENTS.md — Guide for AI agents working on Polypous

Polypous is a Rust layer on top of Burn for building, training and running neural networks
reliably on consumer hardware. **Most of the code is written by AI agents**, and this file is your
entry point, whichever agent or harness you are. Human contributors: see [CONTRIBUTING.md](CONTRIBUTING.md).
The rules are the same. Agent-specific additions live in their own file and point here:
[CLAUDE.md](CLAUDE.md) for Claude Code.

## Read before you work

1. [docs/project-brief.md](docs/project-brief.md): priorities (correctness > stability > ease of use > portability > performance), goals, non-goals.
2. [docs/architecture.md](docs/architecture.md): crates and their boundaries.
   [docs/status.md](docs/status.md): what exists now, what's verified, known limitations, where the
   current milestone starts.
3. The **spec** for the area you are touching, in [docs/specs/](docs/specs/).
4. Relevant **ADRs** in [docs/adr/](docs/adr/). Accepted ADRs are binding.
5. [docs/development-workflow.md](docs/development-workflow.md): how a task goes from start to done,
   and (§8) how a lead agent delegates to cloud and local workers, reviews and merges.

## Hard rules

- **Specs are the source of truth.** If you implement behavior that is not specified, specify it first
  (or in the same change). If code and spec disagree, fix one of them in the same change. Never leave them out of sync.
- **Don't reopen accepted ADRs** in code. To change a decision, write a `Proposed` ADR and stop for the owner's review.
- **Burn and CubeCL are used only in `polypous-backend` and `polypous-quant`** ([ADR-0007](docs/adr/0007-burn-version-pinning.md)).
  No Burn types in any other crate's API.
- **`polypous-ir`, `polypous-formats`, `polypous-polyp` stay pure Rust** with no GPU or Burn dependency.
- **`.polyp` files are data only** ([ADR-0006](docs/adr/0006-polyp-files-are-data-only.md)). Never add a way to run code from them.
- **Inference stays model-agnostic** ([ADR-0016](docs/adr/0016-model-agnostic-inference.md)). All model-specific information
  (special tokens, templates, regexes, defaults, per-model rules) comes from the model files or the model's `.polyp`.
  Never branch on a model's name, architecture or family in code; add data to the `.polyp` (and a generic op if needed),
  and name algorithms generically (a model's name only for file values, reference implementations and a family's own data and tests).
- **Public API rules** in [docs/specs/public-api.md §2](docs/specs/public-api.md#2-wrapper-friendliness-rules-binding-for-all-public-items) apply to every public item of the `polypous` crate.
- **No panics on untrusted input.** Model files, `.polyp` files and graphs are untrusted. Check sizes
  before allocating. `unwrap()`/`expect()` only where an invariant is proven locally (comment why).
- **Numerical code needs reference tests** ([docs/testing-strategy.md](docs/testing-strategy.md)).
  "Looks right" is not done. Never loosen a tolerance to make a test pass without explaining why in the change description.
- **Never fake results.** If a GPU test could not run in your environment, say so explicitly. Do not
  claim it passed.
- **No new dependencies** without checking license compatibility (MIT-compatible only, [ADR-0010](docs/adr/0010-mit-license.md))
  and stating why it is needed.
- Commits and pushes only when the task or the owner asks for them. Work on a branch, not on `main`.

## Environment

- Reference machine: Windows 11 / Debian dual boot, RTX 3060 Laptop (6 GB, CUDA + Vulkan), Intel iGPU,
  16 GB RAM. **No Metal hardware**, so Metal code is compile-checked only. See [docs/hardware-targets.md](docs/hardware-targets.md).
- **Cloud agent sessions have no GPU** (4 vCPU, 16 GB RAM, Ubuntu). There you can run CPU tests and
  Vulkan on lavapipe only, and you must say so in the PR. See [docs/dev-environment.md](docs/dev-environment.md#cloud-environments-for-agents).
- Tasks are GitHub issues on `Jannik0/Polypous`. Read the issue for your task and reference it in the PR.
  `gh api` (REST) works everywhere, for example `gh api repos/Jannik0/Polypous/issues/1 --jq .body`;
  some cloud harnesses refuse `gh`'s GraphQL commands (`gh issue …`, `gh pr …`).
- Setup instructions: [docs/dev-environment.md](docs/dev-environment.md).

## Commands

```bash
cargo fmt --all                                   # format
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --features polypous-cli/cuda,polypous-cli/vulkan -- -D warnings
cargo test --workspace                            # CPU tests, must pass everywhere
cargo test --workspace --features polypous-cli/cuda,polypous-cli/vulkan --no-fail-fast -- --include-ignored --skip mnist --skip llm   # every crate's GPU tests (reference machine)
cargo test --release -p polypous -p polypous-cli -- --ignored mnist   # MNIST training tests (data: fetch_fixtures.py mnist-train mnist-test)
cargo test --release -p polypous --features polypous/cuda,polypous/vulkan --test mnist -- --ignored mnist_reference_losses_on_gpus   # MNIST reference losses on every GPU
cargo run -p polypous-cli --features cuda,vulkan -- devices   # detected devices, isolated probing
```

On PowerShell, refresh `PATH` first if `cargo` isn't found (development-workflow.md §8.5). On 16 GB
machines, build GPU features with `-j 2` (dev-environment.md, "GPU tests"). After
`cargo test`, rebuild `polyp` before using `target/debug/polyp`: the test build contains prober
fault injection.

Reference fixtures (Python environment: [docs/dev-environment.md](docs/dev-environment.md#python-reference-environment)):
`python tools/reference/gen_ops.py --check` (op fixtures match the generator),
`python tools/reference/gen_grads.py --check` (gradient fixtures match theirs),
`python tools/ci/check_fixtures.py` (size budget, sidecars, no subnormals) and
`python tools/reference/fetch_fixtures.py` (large fixtures, hash-verified).

`.polyp` definitions and text generation (M3):

```bash
cargo run -p polypous-cli -- validate polyps/llama.polyp                                      # check a definition
cargo run -p polypous-cli -- generate fixtures/cache/llm-tiny/llama_gqa/llama_gqa-f16.gguf --prompt "Alice was" --temperature 0 --max-tokens 32 --device cpu   # tiny model (fetch_fixtures.py 'llm-tiny-*')
```

Real-model `llm` tests (`#[ignore = "llm"]`, named `llm_*`; testing-strategy.md §3.13, §3.16; #151). A missing
model fails them. The HF directories are gated, local only (publisher's repositories):

```bash
python tools/reference/fetch_fixtures.py tokenizer-llama3-model.gguf   # Llama-3-8B-Instruct Q4_K_M, 4.9 GB
cargo test --release -p polypous --test llama3_8b -- --ignored --exact llm_llama3_8b_matches_llama_cpp_on_the_cpu --nocapture   # the M3 exit test, CPU (also nightly.yml)
cargo test --release -j 2 -p polypous --features polypous/cuda,polypous/vulkan --test llama3_8b -- --ignored --exact llm_llama3_8b_matches_llama_cpp_on_gpus --nocapture   # every GPU, each in its own child process
cargo test --release -j 2 -p polypous --features polypous/cuda,polypous/vulkan --test llama3_8b -- --ignored --exact llm_llama3_8b_memory_diagnostic_on_gpus --nocapture   # #239's memory diagnostic (MEMORY lines), every GPU
cargo test --release -j 2 -p polypous --features polypous/cuda,polypous/vulkan --test device_loss -- --ignored --exact llm_device_loss_in_one_process --nocapture   # #241's reproduction: every GPU in ONE process (POLYPOUS_DEVICE_LOSS_CLEANUP=1: memory_cleanup after each close)
POLYPOUS_LLAMA3_8B_HF_DIR=<Meta-Llama-3-8B-Instruct dir> POLYPOUS_LLAMA32_1B_DIR=<Llama-3.2-1B dir> \
  cargo test --release -j 2 -p polypous --features polypous/cuda,polypous/vulkan --no-fail-fast -- --ignored llm --nocapture   # every llm test, every device (--no-fail-fast: cuda:0's #64 misses must not stop the other binaries)
```

## Conventions

- Rust edition and toolchain pinned in `rust-toolchain.toml`. Run `cargo fmt` and keep clippy clean.
- Errors: `thiserror` per crate, mapped to `polypous::Error` at the facade. Logging: `tracing`, never `println!` in library code.
- Naming: crates `polypous-*`. Op names in the IR are `opset.op_name` (`nn.linear`). JSON fields are `snake_case`.
- Public items get doc comments. Modules with non-obvious algorithms link to the spec section they implement.
- Tests live next to the code (`#[cfg(test)]`) for unit tests and in `crates/*/tests/` for reference/integration tests.
- GPU-only tests are `#[ignore = "gpu"]` and gated on features.
- Keep changes focused: one task, one branch, one PR. Update `CHANGELOG.md` under *Unreleased* for user-visible changes.
- **Attribution:** commit trailers, co-authors and PR footers are whatever your agent or harness
  writes by default, model names included (owner decision, 2026-12-26); there is no rule for them.
  Session links stay forbidden under the next rule.
- **Nothing outside Polypous on GitHub:** commit messages, branch names, PR titles and descriptions,
  issues, reviews and comments never link to, reference or mention anything outside the Polypous
  project. That means no URLs except `https://github.com/Jannik0/Polypous…`, no references to
  other repositories' issues, PRs or commits (`owner/repo#N`, `repo#N`, `owner/repo@sha`, links)
  and no `@` mentions other than the owner. GitHub turns them into backlinks on the other project,
  and a closing keyword in front of one ("fix <link>") closes the other project's issue or PR when
  the Polypous PR merges. Name an upstream problem by its
  [register ID](docs/upstream-findings.md) (`M1-13`) instead. **Never link an agent session**
  (a `claude.ai/code/session_…` URL, a `Claude-Session` trailer or any other harness's session
  link or trailer), even if your environment asks for one. The only exceptions are the fixed
  footers harnesses append, which link a product page and not a session (the list is
  `HARNESS_FOOTERS` in [`tools/ci/check_pr_text.py`](tools/ci/check_pr_text.py); a new harness's
  footer is added there). Files in the repository (the register, docs, code comments) may still
  link upstream, because file contents create no backlinks; a PR that changes such a file
  describes the change by register ID. The PR-text CI job enforces this for PR titles and
  descriptions; commit messages on branches are checked in review.
- **Email addresses:**
  - **Commit authors** use whatever address the contributor's git is configured with
    (`git config user.email`, ideally their GitHub no-reply address) or the harness sets. Agents
    never change it and never invent one. If none is set, stop and ask the person you work for.
  - **File contents** (code, docs, fixtures, PR and issue text) contain no personal email address
    except the owner's GitHub no-reply address, `38440534+Jannik0@users.noreply.github.com`, where
    the project needs it. The no-reply addresses of bots and agent vendors are fine.

## Where things go

| You are adding… | Put it in… | Also update… |
|---|---|---|
| A new IR op | `polypous-ir` catalog + `polypous-backend` impl | `docs/specs/graph-ir.md` opset list, reference test |
| A new quant format | `polypous-quant` | `docs/specs/quantization.md`, bit-exact fixture |
| A new architecture family | `polyps/<name>.polyp` (never model-specific code, ADR-0016) | Model test against reference; generic ops/components it needs first |
| A pipeline component | `polypous-pipelines` | `docs/specs/pipelines.md`, reference test |
| A design decision | `docs/adr/NNNN-*.md` (Proposed) | ADR index |
