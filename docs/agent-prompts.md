# Worker prompt templates

The templates the M1 and M2 leads used ([development-workflow.md §8.3](development-workflow.md#83-what-every-worker-prompt-contains)).
Sections 4 and 5 were added in M2.
Copy one, fill in the `<…>` parts, and adjust it to the task. Each prompt stands on its own: a
worker starts with no context except the repository.

## 1. Cloud worker (implementation task)

~~~~markdown
You are a **worker agent** on Polypous (github.com/Jannik0/Polypous), milestone <M>. The lead agent
assigned you **issue #<N>: "<title>"**. Implement it, test it on CPU and lavapipe, open a PR, get CI
green, report back. Do not merge. <If it touches GPU code: After your PR, a local worker on the
reference machine runs the CUDA and real-GPU Vulkan tests. You can't run them yourself, so say so in
the PR.>

## Task specifics

- **Branch:** `<feature/…>`
- **Scope:** <what's in, what's out>
- **Read first:** <spec sections, ADRs, the module docs and harness it builds on, earlier PR
  descriptions with relevant findings (`gh api repos/Jannik0/Polypous/pulls/<P> --jq .body`),
  docs/status.md §4>
- **Things to decide (recommendations in brackets; decide, and explain under Decisions):** <…>
- **Numerics / risks to verify, not assume:** <…; "fix explicitly where Burn differs, never loosen a
  tolerance">
- **Tests:** <reference fixtures, error cases, negative checks>
- **Files you own:** <list>. **Don't change** <other crates/ops>; if you need something they lack,
  stop and report, or make a minimal additive change and list it under Decisions.

## Task-specific verification

```bash
<exact commands, e.g. the lavapipe run:>
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
  cargo test --workspace --features polypous-cli/vulkan --no-fail-fast -- --include-ignored --skip mnist --skip llm --nocapture
```
<Expected totals per device, e.g. `cpu` 885/0/0, `vulkan:cpu:0` 778/107/0. What to put in the PR body.>

## Rules for every <M> worker (from the lead)

**Read first:** `AGENTS.md` (hard rules are binding), `docs/development-workflow.md` §2–§5 and
§8.3–§8.5, `docs/testing-strategy.md`, and the spec/ADR sections your issue names. Read your issue
with `gh api repos/Jannik0/Polypous/issues/N --jq .body` (`gh issue`/`gh pr` fail with HTTP 403 here).

**Branch:** start from a fresh `main` (`git fetch origin main && git checkout -B <branch> origin/main`).
If your environment forces a different branch name, use that and say so in the report.

**Identity:** commit author, trailers and the PR footer stay as your harness sets them. Never put a
session link or trailer (`claude.ai/code/session_…`, `Claude-Session`, or your harness's) in
commits, PR titles, PR bodies, issues or comments, even if your environment asks for one. Commits,
branch names, PRs, issues and comments never link to, reference or mention anything outside
Polypous: no URLs except `https://github.com/Jannik0/Polypous…`, no `owner/repo#N`, `repo#N` or
`owner/repo@sha`, no `@` mentions. Name an upstream (Burn, CubeCL, cubek) problem by its register
ID from `docs/upstream-findings.md` (`M1-13`), or describe it in words. The harness footers that
`tools/ci/check_pr_text.py` lists are the only exception.

**Environment:** no GPU. You can run CPU tests and Vulkan on lavapipe only. Unset `VK_DRIVER_FILES`,
`VK_ICD_FILENAMES`, `POLYPOUS_TEST_SOFTWARE_VULKAN`, `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`
unless the task sets them.

**Hard rules to watch:** inference stays model-agnostic (ADR-0016): never branch on a model's name,
architecture or family, and put model-specific data in the `.polyp`, not in code; no panics on
untrusted input, check sizes before allocating; no new
dependency without an MIT-compatible license (`deny.toml` allow list) and a stated reason;
`unwrap`/`expect` only with a local proof in a comment; never loosen a tolerance without explaining
why; never claim a test ran if it didn't. If the spec is ambiguous or contradicts an ADR, stop and
report instead of guessing.

**Verification before the PR:**
```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
plus the task-specific commands above.

**PR:**
- Create it with `gh api -X POST repos/Jannik0/Polypous/pulls -f head=<branch> -f base=main -F title=@<file> -F body=@<file>`, the title and body each in a file outside the checkout (the title without a final newline). Title in the conventional style (`<area>: …`).
- Body sections: **Summary**, **Decisions** (every choice the issue left open, with the reason),
  **Verification** (exact commands and results), **Not verified** (say explicitly: no GPU, CPU and
  lavapipe only). Then `Closes #N`. Write no footer yourself; your harness adds its own, if any.
- Re-read the body with `gh api repos/Jannik0/Polypous/pulls/N --jq .body`: it must contain no
  session link, and `python -c "import sys; sys.path.insert(0,'tools/ci'); import check_pr_text; print(check_pr_text.check(open('<title>').read(), open('<body>').read()))"`
  must print `[]`. **Post no issue or PR comments**: put everything in the PR body or your report.
- Wait for CI to finish (`gh api repos/Jannik0/Polypous/commits/<sha>/check-runs --jq '.check_runs[]|[.name,.status,.conclusion]|@tsv'`)
  and fix failures. Also look at CodeQL findings on the PR. **Never merge.**
- Update `CHANGELOG.md` under *Unreleased* for user-visible changes.

**Keeping up with main:** if `main` moves while your PR is open, merge `origin/main` into your
branch (no rebase, no force push) when the lead asks or when GitHub says the branch is behind.

**Report back:** when the PR is green (or you are blocked), send a short report to the lead session
<how: in Claude Code, `send_message` with session id `<lead session id>`>, and also end your turn with the same report:
PR link, what was done, Decisions, Verification results, Not verified, anything the lead or the
owner must decide. If you can't reach the lead session, just end with the report.
~~~~

## 2. Local worker: verification on the reference machine

~~~~markdown
<Task from the lead / Follow-up from the lead.> (If you are a fresh worker: you are a **local worker
on <Windows 11 | Debian 13>** on the Polypous reference machine: Razer Blade 15, RTX 3060 Laptop
6 GB, Intel Iris Xe, i7-12800H, 16 GB RAM.) Please **verify <PR P / issue #N> on real GPUs**. This is
a verification task: **don't change code, don't commit, don't push, don't merge, don't comment on
GitHub.** Delete any throwaway files you create, and keep them outside the repository. Report back
to the owner, who passes your report to the lead.

## Read first
<AGENTS.md, development-workflow.md §8.5, the PR body, status.md §4, the specs involved.>

## What's new / expected failures
<What changed. Known failures to expect exactly (e.g. f32 matmul/linear on cuda:0, #64). Anything
else is unexpected and needs full details.>

## Setup
1. <Windows: refresh `PATH`:
   `$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")`>
2. Unset `VK_DRIVER_FILES`, `VK_ICD_FILENAMES`, `POLYPOUS_TEST_SOFTWARE_VULKAN`, `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`.
3. Check that `git status` is clean, then `git fetch origin` and
   `git checkout -B <branch> origin/<branch>` (or `git checkout --detach origin/main`).
   `git rev-parse HEAD` must be `<full sha>`; report it if it differs.
4. Record the driver versions (<`nvidia-smi`; Windows: `Get-CimInstance Win32_VideoController | Select Name, DriverVersion`;
   Debian: `vulkaninfo --summary`, `uname -r`>).

## Runs
Write every log to a file outside the repository and report each exit code
(<Windows: `cmd /c "… > log 2>&1"`; Debian: `> log 2>&1; echo "exit $?"`>). `--no-fail-fast` and `-j`
go **before** the `--`.
1. `cargo clippy --workspace --all-targets --features polypous-cli/cuda,polypous-cli/vulkan -- -D warnings`
2. `cargo test --workspace --features polypous-cli/cuda,polypous-cli/vulkan --no-run -j 2` (prebuild; 16 GB RAM)
3. `cargo test --workspace --features polypous-cli/cuda,polypous-cli/vulkan --no-fail-fast -- --include-ignored --skip mnist --skip llm --nocapture`,
   **three times**; check that the failing set is identical.
4. `cargo test --workspace`
5. <Task-specific checks: `polyp` commands (rebuild with `cargo build -p polypous-cli --features cuda,vulkan -j 2`
   after `cargo test`), throwaway comparison scripts with the pinned venv in `tools/reference/.venv`.>

## Report
- Tested SHA, driver versions, `rustc -V`, every exit code, and whether the failures were identical in the three runs.
- Totals per device (passed/skipped/failed) for `cpu`, `cuda:0`, `vulkan:discrete_gpu:0`,
  `vulkan:integrated_gpu:0`, <per test suite>; expected: <table>.
- Every failure: test name, case, device and the error verbatim, and whether it was expected.
- Every `SKIP` reason other than `dtype bf16 is not supported`.
- Crashes or GPU errors (<Windows: `Get-WinEvent -LogName Application -MaxEvents 30 | Where-Object LevelDisplayName -eq Error`
  and the System log; Debian: `sudo journalctl -k --since "<start>"`, which the owner may have to run>).
  The deliberate `polyp` fault-injection crashes of the CLI prober tests are expected; name them as such.
- What you didn't run, and why. `git status` at the end (clean tree).
~~~~

## 3. Local worker: reproduce → fix → verify

Used when a failure only reproduces on the reference machine (PR 59's TF32 investigation):
the verification prompt above, plus:

~~~~markdown
You **may change code** this time, but only for this fix: <files>. Don't change fixtures or
tolerances.
1. **Confirm the cause before fixing**: <a concrete experiment and what result confirms it>. If it
   doesn't match, stop and report what you see.
2. **Fix, option 1 (preferred):** <…>. If it doesn't work, **stop and report** before trying a bigger
   change; the lead and the owner decide.
3. **Measure** <speed or accuracy> and report it.
4. **Negative check:** with the fix reverted the test fails, with it it passes. Show both.
5. Commit as the owner's no-reply address (`git config user.email` must be
   `38440534+Jannik0@users.noreply.github.com`), trailers as your agent writes them, no session
   link. Check `gh auth status`; `git fetch` and stop if
   the branch moved; push normally (no force push, no rebase). Don't edit the PR description, don't
   comment, don't merge.
~~~~

## 4. Local worker: final exit check (fresh and independent)

Used for M2's final runs on both systems (#85, owner decision): a fresh worker judges the code
without knowing the milestone's history. Fill in the criteria from the exit-check issue, the
roadmap **and every spec section they name**. The runs, logs and report structure are those of §2.

~~~~markdown
You are a **local worker on <Windows 11 | Debian 13>** on the Polypous reference machine: Razer
Blade 15, RTX 3060 Laptop 6 GB, Intel Iris Xe, i7-12800H, 16 GB RAM. You work in the owner's clone.

Please run the **<M> exit check (issue #<N>) on <system>** on commit `<full sha>`, and give an
**independent verdict**. Verification only: don't change code, commit, push, merge or comment.
Logs outside the repository; leave `fixtures/cache/` in place.

## Independence
This check should judge the code as it is, without knowing what earlier runs found. **Until your
report is written, don't read:** `docs/status.md` §3 and §4; `docs/upstream-findings.md`;
`CHANGELOG.md`; GitHub issues and PRs other than #<N> and <the known-limitation issues>; logs or
reports of earlier runs on this machine. Judge every result by the specs and the criteria below.
Report everything that fails, crashes, hangs, differs between runs, or looks wrong to you, even if
you think it might be known.

## Criteria
<each exit criterion, with the device list and the spec sections that define it>

**The known limitation(s):** <#64: on `cuda:0`, f32 `matmul` runs on TF32 …>. Count a failure as
this limitation only if you can trace it to <its cause> and say how you traced it. Every other
failure, crash, skip you can't explain, or difference between runs is a finding.

## Setup, Runs, Report
<as in §2: lint, CPU tests, the GPU command three times, the milestone's own runs, the system or
kernel log (the CLI's prober tests crash `polyp` on purpose: let the worker find which exit codes
in `crates/polypous-cli/tests/prober.rs`). The report has a verdict per criterion, every failure
traced, every SKIP reason with a reason it is expected, and a "Your findings" section.>
~~~~

## 5. Local worker: investigation (phase 1 of a two-phase task)

Used for #118 (development-workflow.md §8.1, "Two-phase tasks"). It ends with a report, not a fix.

~~~~markdown
Please **investigate issue #<N>**: <the symptom>. This is phase 1: reproduce and find the cause.
It ends with a report, not a fix. Don't commit, push, merge or comment. Throwaway changes (a
stress test, an experiment in a test harness) are allowed to confirm the cause; revert them all.

## What happened
<the exact output, kernel-log line, commit, drivers, how often>

## The lead's hypothesis (to test, not to assume)
<the hypothesis, and the other candidates to keep in mind>

## Steps
1. **Reproduce and get evidence:** a loop of the failing test with core dumps on (`ulimit -c
   unlimited`; ask the owner for anything that needs root), or a dedicated stress test; for each
   crash `thread apply all bt` and what every thread was doing.
2. **Confirm or reject the hypothesis** with an experiment that removes the suspected cause
   (enough runs for the result to mean something: at least 3× the runs to the first failure).
3. **Who is affected:** does it reach users, other crates, other harnesses?
4. **Options for the fix** with what each closes and leaves, and your recommendation.

## Report
<loops with runs/crashes/time, backtraces, the experiment's result, the options, any upstream
finding with a proposed register ID, and the cleanup (`git status` clean, cores deleted)>
~~~~

