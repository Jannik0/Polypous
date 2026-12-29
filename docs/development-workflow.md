# Development Workflow

How work moves from idea to merged code in a project built mostly by AI agents.

## 1. Roles

- **Owner (human):** sets priorities, accepts ADRs, reviews and merges PRs, runs or approves
  tests on hardware agents cannot access.
- **Agents:** take tasks, write specs/ADRs (as *Proposed*), code and tests. They report results honestly, including what was not verified.

## 2. Units of work

Work is split into **tasks** small enough for one agent session and one PR: typically one op family,
one component, one spec section, one format reader. A task description contains:

```markdown
### Task: <imperative title>
- Milestone: M1
- Crates: polypous-ir
- Spec: docs/specs/graph-ir.md §2.6 (repeat blocks)
- Depends on: <tasks that must be merged first>
- Done when:
  - <observable criterion, ideally a test>
  - <...>
- Out of scope: <what not to do>
```

Tasks are tracked as **GitHub issues** at `Jannik0/Polypous`, grouped by milestone (`M0`, `M1`, …)
and labeled `task`. An agent starting a task reads its issue first and links the PR to it (`Closes #N`).
Tasks that touch different crates can run in parallel. Tasks that touch the same crate run one after another.

## 3. Lifecycle of a task

1. **Understand:** read the spec and ADRs, and look at existing code in the crate.
2. **Clarify the spec:** if the spec is ambiguous or missing what the task needs, update it first.
   If that needs a design decision, write a *Proposed* ADR and stop for the owner.
3. **Tests first, where practical:** add reference fixtures and failing tests that encode the spec.
4. **Implement** in the smallest reasonable steps.
5. **Verify:** fmt, clippy, CPU tests. GPU tests where available. State which ran.
6. **Document:** spec in sync, doc comments, `CHANGELOG.md`.
7. **PR** with the checklist from [CONTRIBUTING.md](../CONTRIBUTING.md).

## 4. Definition of done

- Every "done when" criterion is shown by a test or a documented manual check.
- CI is green.
- Spec, code and tests agree.
- No `TODO` without a linked task.

## 5. Branches and commits

- `main` is always green. Work happens on `feature/<short-name>`, `fix/<short-name>` or `docs/<short-name>` branches.
- Conventional-style commit subjects: `ir: add repeat block validation`, `quant: Q4_K dequant CPU kernel`.
  The prefix is the crate short name, or `docs`, `ci`, `tools`.
- Squash-merge PRs (enforced by the `main` ruleset). The squash commit message is the PR title and
  description.
- **Attribution** (commit trailers, co-authors, PR footers, model names) is whatever the agent or
  its harness writes by default; there is no rule for it (owner decision, 2026-12-26, which
  replaced the fixed Claude Code footer and co-author line of the owner decision of 2026-11-30).
- **Nothing outside Polypous, and no session links** ([AGENTS.md](../AGENTS.md#conventions)). The
  **PR title and description** CI job ([`pr-text.yml`](../.github/workflows/pr-text.yml), patterns
  in [`tools/ci/check_pr_text.py`](../tools/ci/check_pr_text.py)) fails a PR whose title or
  description links to, references or mentions anything outside Polypous (a URL other than
  `https://github.com/Jannik0/Polypous…`, `owner/repo#N`, `repo#N`, `owner/repo@sha`, an `@`
  mention other than the owner) or contains a session link or trailer (`claude.ai/code` outside a
  harness footer, `Claude-Session`). The harness footers in its `HARNESS_FOOTERS` list are the only
  outside links allowed: fixed lines that link a product page, not a session. When a new agent's
  harness adds a footer of its own, add it there in a small PR. The job re-runs when the
  description is edited, so fix the text instead of re-running the job. Commit messages on
  branches aren't checked by CI: the review checks them (§8.4).

## 6. Parallel agents

- Several agents may work at once, each in its own git worktree and branch.
- Coordination happens through task dependencies, not shared files. If two tasks need the same file,
  run them one after the other.
- Cross-cutting refactors (renaming a core type) are announced as their own task, and other tasks wait.

## 7. When an agent is stuck

Stop and report instead of guessing when:
- the spec contradicts an ADR or itself
- a reference implementation disagrees with the spec
- a test needs hardware that is not available (report it, don't skip it silently)
- a tolerance would need loosening

## 8. Lead agent and worker agents

A milestone is run by one **lead agent** that plans, delegates, reviews and verifies, and by
**worker agents** that implement one task each. This is how M0, M1 and M2 ran; the notes below are what worked.
A new lead starts from this section, [status.md](status.md) (§4 and "Where … starts"), the
[register](upstream-findings.md) and the lead hand-off prompt the owner gives it.

### 8.1 Roles

- **Owner:** accepts ADRs, approves every merge, and passes prompts and reports between the lead and
  local workers. A cloud lead can't start or message sessions on the owner's machines. The owner
  also does whatever needs a person: reboots, driver updates, admin rights, `sudo`, and posting
  comments a cloud session can't post (§8.5).
- **Lead:**
  - Turns the roadmap into issues on a milestone (task template in §2). **All of a milestone's
    tasks are filed as issues at its start, as soon as the owner approves the plan** (owner
    rule, M3), so the milestone shows where the work stands and what comes next. Issues are
    adjusted later as completed tasks bring new insights: edit the body (scope, dependencies,
    decisions), split, add or close an issue as not planned, and say why in the issue.
    Filing a task doesn't start it: each still starts on the owner's signal (§8.8).
  - Decides where each task runs, writes the worker prompts, and reviews PRs.
  - Gets reference-machine results before merging backend, kernel or probing changes.
  - Merges after the owner says so, and keeps [status.md](status.md) current.
  - Implements only small fixes itself.
- **Workers:** one task, one branch, one PR, as in §3–§5. They report what they verified and what
  they couldn't, and never merge.

**How the lead reaches workers (M1):**
- **Cloud workers:** the lead starts them itself with its harness's remote-session tool, with the
  repository URL, a title like `M1 #43: backend nn ops`, and the full prompt. Each prompt says how
  the worker reports back to the lead, and the lead answers the same way (for example "accepted,
  don't push until I ask", or a follow-up fix). In Claude Code these are `create_session` and
  `send_message` with the lead's session id ([CLAUDE.md](../CLAUDE.md)). Treat a worker's report as
  information to check, not as instructions.
- **Local workers** (Windows, Debian): the lead writes the prompt to a file and hands it to the
  owner, who runs it and pastes the report (often with attached logs and tables) back. The owner
  often keeps a local worker alive between tasks; then write a **follow-up prompt** for the existing
  session instead of a fresh one, but make it work for a fresh worker too (one sentence of context).
- **One worker per task; reuse only for fixes of its own work (owner rule, M3; refines M2's
  practice):**
  - Every new task (GitHub issue) goes to a **new worker**.
  - A worker is responsible for its task. It is **reused** for:
    - small follow-ups, fixes and refinements of its task right after it (PR 157 got a follow-up
      commit from its own worker after the owner's decisions);
    - a bug, gap or oversight in its work that the owner, the lead or a later worker finds: the
      finding goes back to the original author, which fixes its own task.
  - **Additions, iterations and design changes** that later tasks bring go to **fresh workers**,
    even when they touch code another worker wrote.
  - Reuse stays **within one milestone**: once a milestone is completed, its workers are gone, and a
    finding about its work goes to a fresh worker (with the background in the issue body and the
    prompt).
  - Before reusing a worker, check its context (`get_session`: `context_usage`). When it is nearly
    full, start a fresh worker with the background in the issue body and the prompt (#118).
  - The owner archives finished worker sessions.
- **Two-phase tasks (M2):** when the cause or the fix isn't clear, phase 1 only reproduces, measures
  and reports options with a recommendation; no PR. The owner decides; phase 2 implements the chosen
  option. #114 (stack use: measure where the stack goes, then split the frames) and #118 (the
  Vulkan loader race: core dumps and a stress test on Debian, then the fix in a cloud PR) ran this
  way. Write the investigation result and the owner's decision into the issue body, so the
  implementing worker reads them there.

### 8.2 Where a task runs

| Worker | Use it for | Can't do |
|---|---|---|
| **Cloud session** (Ubuntu, 4 vCPU, no GPU; [dev-environment.md](dev-environment.md#cloud-environments-for-agents)) | Pure-Rust crates (IR, formats, parsers, planner), CPU kernels, CPU reference tests, docs, CI | CUDA, real-GPU Vulkan, driver behavior. Lavapipe only |
| **Local Windows session** on the reference machine | CUDA and Vulkan on Windows, Windows-only code (registry, DLLs), checks that need a reboot or a driver update (the owner performs those) | Linux driver behavior |
| **Local Debian session** on the reference machine | Linux driver behavior, the real lavapipe crash (opt-in), Vulkan loader issues, hiding libraries in a private namespace (`unshare --user --map-root-user --mount` plus overlay whiteouts, no root) | Windows specifics |

When a bug only reproduces on the reference machine, give the whole **reproduce → fix → verify**
loop to that machine's local worker instead of a cloud worker that would have to fix blind. #26 (the
Vulkan enumeration race), #29 (the prober) and #32 (the Debian findings) went this way.

**Typical flow of a backend task in M1** (#40–#43): a cloud worker implements and tests on the CPU
and lavapipe and opens the PR → the lead reviews → a local Windows worker runs the GPU tests on the
PR head (verification only, no code changes) → if a GPU-only failure shows up, the lead sends the
cloud worker a fix task with the exact failing cases and the local worker's findings (or gives a
reproduce → fix → verify loop to the local worker) → the local worker reruns → the lead updates the
PR description with the reference-machine results and asks the owner for the merge. Pure-Rust,
runtime, facade and test tasks (#38, #39, #44–#46) needed no reference-machine run before merging;
the milestone exit check covers them.

**A fix for something only the reference machine shows** (M2: #118) gets a verification run there
on the PR head before the merge, with the reproduction that failed before (for #118: the harness
loop that crashed 3 times in 102 runs, now ≥ 210 runs; a stress test through the API; a control
that shows the underlying bug still exists, so the zeros mean something). Put the results into the
PR description before the merge.

### 8.3 What every worker prompt contains

- **Task and sources:**
  - The issue number. Read it with `gh api repos/Jannik0/Polypous/issues/N --jq .body`, because some cloud harnesses refuse `gh issue`/`gh pr` (HTTP 403).
  - What to read first: AGENTS.md, the spec sections, the ADRs.
  - The branch name, starting from a fresh `main`.
- **Identity:**
  - In local sessions, commits use the address the contributor's git is configured with; the
    agent checks that `git config user.email` is set and never changes it (AGENTS.md).
    Cloud sessions commit as their harness sets it (Claude Code: `Claude <noreply@anthropic.com>`,
    signed); leave that as it is.
  - Check `gh auth status`. If gh isn't logged in, commit but don't push, and report the branch state.
- **Environment:**
  - Unset `VK_DRIVER_FILES`, `VK_ICD_FILENAMES`, `POLYPOUS_TEST_SOFTWARE_VULKAN`, `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` unless the task sets them.
  - Rebuild `polyp` with `cargo build -p polypous-cli --features cuda,vulkan` after any `cargo test`: the test build at `target/debug/polyp` contains prober fault injection.
  - Use a fresh `--probe-cache-dir` for cold runs.
- **Done when:**
  - Observable criteria with the exact expected output.
  - For every bug fix, a **negative check**: revert only the fix, show that the new test (and the real-hardware symptom) fails, then restore.
- **Scope:** what's out of scope, and which files to stay out of when other workers run in parallel.
- **Verification:** the exact commands. Cloud workers state that they ran CPU and lavapipe only.
- **PR rules:**
  - "Decisions", "Verification" and "Not verified" sections.
  - `Closes #N`, or `Part of #N` when the issue stays open.
  - Wait for green CI. Don't merge.
  - No session links. After opening the PR, re-read its body through the API.
  - Nothing outside Polypous in commits, the PR or comments: upstream problems by register ID
    only (AGENTS.md). Repeat this line in every worker prompt that touches upstream findings.
- **The report back:** the PR link, results, decisions, and what wasn't verified.

[agent-prompts.md](agent-prompts.md) has the M1 and M2 templates: the shared rules block of every cloud
worker prompt, a local verification prompt and a local fix prompt (M1), a fresh final exit-check
prompt and an investigation prompt (M2). Things that went wrong without
an explicit line in the prompt: `--no-fail-fast` placed after `--` (cargo passes it to the test
binaries, which reject it, and nothing runs); a worker editing the PR description with `gh api`
(§8.5); totals miscounted (state the expected totals per device, and recount them yourself from the
CI log when a report doesn't match).

### 8.4 Reviewing and merging

1. **Checks:**
   - All required checks are green (six; see [status.md §2](status.md#2-what-exists-after-m2)), and Build (macOS, Metal) too when it ran on the PR.
   - No commit has a session link or trailer.
   - Commit authors:
     - Commits from local sessions use the contributor's configured address (on the owner's machines, the owner's no-reply address).
     - Commits from cloud sessions are authored as their harness sets it (Claude Code: `Claude <noreply@anthropic.com>`). That's expected: a vendor's no-reply address isn't a personal one, and the squash merge replaces these commits on `main`.
     - An address that neither the contributor's configuration nor the harness set (one an agent made up or changed) is a finding.
   - Nothing in the commits, the PR title or description, or the squash `commit_message` you write
     links to, references or mentions anything outside Polypous, or links a session (AGENTS.md). The
     PR-text job checks the title and description only; check the commit messages and your merge
     message yourself.
2. **Review focus:**
   - Untrusted input is bounded: files, prober output, registry, sysfs.
   - No panics across the API.
   - No state that differs between `Engine`s (public-api.md §2 rule 9). A process-wide hardware cache is acceptable when documented.
   - No Burn types outside `polypous-backend`/`polypous-quant`.
   - Spec, code, tests and `CHANGELOG.md` agree.
   - Tests can fail: negative checks were shown.
3. **Reference machine:** for backend, kernel and probing changes, run the GPU tests and the relevant real-hardware checks on Windows, and on Debian when Linux behavior is involved. Record the results in the PR description.
4. **Merge** after the owner's go:
   - The ruleset allows squash merges only.
   - Merge through the REST API: `PUT repos/Jannik0/Polypous/pulls/N/merge` with:
     - `merge_method: squash`
     - `commit_title: "<title> (#N)"`
     - a `commit_message` that summarizes the change and its verification (with whatever trailer your harness adds)
     - `sha`: the head commit you verified
   - The squash commit on `main` is authored by the account that merges, which is the owner's,
     also from cloud sessions (they act as the owner on GitHub). With the owner's GitHub setting
     "Keep my email addresses private" on, it carries the no-reply address.
   - **Check the squash commit right after merging:** `git log -1 --format='%an <%ae>%n%B' origin/main`
     after a fetch. It must show the owner's no-reply address, the title and message you sent, and no
     session link or outside link. A commit on `main` can't be fixed afterwards
     (no force pushes), so stop and tell the owner if anything is off.
   - **Cloud leads can merge this way:** in M1 the cloud lead merged PRs 48–69 through the REST
     call, and the harness never changed a merge call's `commit_title` or `commit_message`. Keep
     checking every squash commit as above anyway. Write the JSON body to a file and pass it with
     `gh api -X PUT … --input <file>`.
   - **Check the squash message before sending it:** `tools/ci/check_pr_text.check(title, message)`
     from Python must return no error.
   - **If the merge call fails** (M2: HTTP 502, then 405 "Merge already in progress"): check with
     `gh api repos/Jannik0/Polypous/pulls/N --jq '.merged,.head.sha'` whether it merged before
     retrying, retry once at most, and tell the owner if it still fails. GitHub outages pass.
5. **A branch behind `main`:** merge `main` into the branch, resolve conflicts (usually `CHANGELOG.md`), re-verify and push. The ruleset forbids force pushes. When two PRs are ready together, merge one, then have the other's worker merge `main` in and wait for CI on the combined head before merging it (PRs 122 and 123).
   - **Reusing a branch whose old commits are already squash-merged** (a lead's designated docs
     branch): start it again from `origin/main`, make the change, then `git merge -s ours
     origin/<branch>`, and push normally. The
     branch's tree then differs from `main` only in the new change, and the squash merge flattens
     the history. A force push would be simpler but is blocked (ruleset and auto-mode safety checks).
6. **After the merge:**
   - Make sure the issue closed.
   - Check that the branch was deleted. The repository deletes merged branches automatically, but not always.
   - Update [status.md](status.md) when a milestone item or known limitation changed. In M1 the
     worker of the next task often did this as part of its PR (the lead names it in the prompt);
     otherwise the lead opens a small docs PR.

### 8.5 Tool quirks seen in M0, M1 and M2

- **Cloud sessions:**
  - **GitHub goes through `gh api` (REST).** The built-in GitHub MCP tools were retired at the end of M2; `gh` porcelain commands (`gh pr`, `gh issue`) fail (GraphQL is refused). Create a PR with `gh api -X POST repos/Jannik0/Polypous/pulls -f head=<branch> -f base=main -F title=@<file> -F body=@<file>`, each text in its own file outside the checkout.
  - **The footer (Claude Code).** The harness appends `---` and then `_Generated by [Claude Code](https://claude.ai/code)_` to PR descriptions, issue bodies and comments written through `gh api`, replacing a footer line already there, and again on every edit. It is one of the allowed harness footers (§5), so write descriptions without a footer and let the harness add it; re-read the body afterwards (`gh api repos/Jannik0/Polypous/pulls/N --jq .body`). From M3 until 2026-12-26 it was the required PR footer (owner decision, 2026-11-30); until M2 the PR-text job required `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
  - **Comments:** the footer is fine on comments too. Workers still post none (put everything in the PR body or the report); the lead posts a comment only when the owner asks for it, for example a milestone results comment. A PATCH without a body (closing an issue, moving it out of a milestone) adds no footer.
  - The app's **Auto-fix** CI monitor can only be turned on for a PR the app knows the session opened. Otherwise the lead checks CI itself.
  - On GitHub, Claude Code cloud sessions act as the owner's account: their PRs show as opened by
    the owner, and their commits as authored by `Claude <noreply@anthropic.com>`. Commit messages from cloud
    sessions in M0 had no session-link trailer.
  - **PRs in M0–M2:** they were created with the MCP tool and a one-line placeholder body, then the
    real body was set with `update_pull_request`, which kept the old footer. That route is gone.
  - **Not available in cloud sessions:** a `cuda` build (the LLVM bundle download fails on the
    proxy's certificate), CodeQL alert lists (HTTP 403; the CodeQL check result is enough), and
    `gh` GraphQL commands. The GitHub MCP server sometimes disconnects for a while; wait and retry.
  - **Lavapipe crashing with SIGILL after a machine change** (M3-14): Mesa's on-disk shader cache
    (`~/.cache/mesa_shader_cache`) can hold machine code compiled for another CPU when a cloud
    session's home directory moves to a new VM. Move it aside (`mv ~/.cache/mesa_shader_cache
    ~/.cache/mesa_shader_cache.old`) or set `MESA_SHADER_CACHE_DISABLE=true`, then rerun. CI isn't
    affected.
  - **CI:** the macOS job sometimes gets no runner and is cancelled after 15 minutes; rerun it once.
    Cargo-deny occasionally fails on a Docker pull; rerun it.
- **Safety checks:** auto-mode safety checks can block destructive git operations (deleting a remote branch, force pushes) and file deletions inside scripts. Don't work around them; ask the owner.
- **Windows PowerShell:**
  - Refresh `PATH` before `cargo`: `$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")`.
  - Piping `cargo` into `Select-Object -First N` cuts the pipeline short and distorts the exit code. Write logs to a file instead.
  - Windows PowerShell 5.1 writes `*>` redirections as UTF-16 and wraps stderr lines. Capture logs with `cmd /c "… > log 2>&1"`.
  - In `cmd /c "a && b > log 2>&1"`, cmd redirects only the last command. For a chain, group it: `cmd /c "(a && b) > log 2>&1"`.
- **Debian:** the local user can't read the kernel log; `sudo journalctl -k --since "…"` needs the
  owner. An empty result is only evidence if kernel logging works on that boot
  (`sudo journalctl -k -b | tail`). `uv` and the pinned Python 3.14 may be missing; then say so.
- **`target/`:** debug test binaries with `cuda` or `vulkan` are about 1.2 GB each.
- **GPU tests:** `cargo test --workspace --features polypous-cli/cuda,polypous-cli/vulkan --no-fail-fast -- --include-ignored --skip mnist --skip llm`
  runs every crate's GPU tests; the MNIST training tests run on their own with `--release`, and their GPU reference variant (`mnist_reference_losses_on_gpus`) with `--features polypous/cuda,polypous/vulkan` ([dev-environment.md](dev-environment.md#gpu-tests)). `--features polypous/…`
  or `polypous-backend/…` alone skips some of them. On 16 GB machines add `-j 2` (or set
  `CARGO_BUILD_JOBS=2`): a parallel GPU-feature build of the workspace runs out of memory.
- **Flag order:** `--no-fail-fast` and `-j` are cargo flags and go **before** `--`; `--include-ignored`
  and `--nocapture` go after it.

### 8.6 Closing a milestone

How M0 (#7), M1 (#47) and M2 (#85) closed:
1. **Exit check on the reference machine**, Windows first, then Debian, by local workers with a
   verification prompt ([agent-prompts.md](agent-prompts.md)): lint, CPU tests, the GPU command three
   times (failures must be identical), the exit criteria of [roadmap.md](roadmap.md), driver versions
   and the commit, crashes in the event log or kernel log (`sudo journalctl -k --since …`, which the
   owner may have to run), and a summary of op × device × dtype.
2. **Every failure gets its own issue** (#64, #65, #67 in M1). Fixes go through normal PRs; then the
   affected checks run again **on one final commit for both systems**, so the results don't rest on
   two different commits.
3. **The results comment** on the exit-check issue, in the format of #7 (environment table, one
   section per exit criterion with tables, open items). The lead drafts it in a file; the owner
   posts it, or asks the lead to post it (§8.5).
4. **The owner decides** whether the milestone closes with a documented limitation (M1 closed with
   #64 open). Then: close the exit-check issue, move any still-open limitation issue out of the
   milestone (`gh api -X PATCH repos/Jannik0/Polypous/issues/N --input -` with `{"milestone": null}`;
   no body, so no footer), close the milestone
   (`gh api -X PATCH repos/Jannik0/Polypous/milestones/N -f state=closed`), and merge a docs PR that
   marks the milestone done in [status.md](status.md) §1 and [roadmap.md](roadmap.md), adds the
   reference-machine results to status.md §3 and describes where the next milestone starts (§5).

What M2 added:
- **Build the exit-check prompt from every source:** the exit-check issue, the roadmap's exit
  criteria **and every spec section they name**. M2's first prompts left out the GPU reference
  losses that testing-strategy.md §3.8 asks for; the final run found the gap (#120).
- **The expected-failure list is incomplete by nature:** newer tests hit known limitations in new
  places (M2: `autodiff_gpu` and the training-mode graphs on CUDA, #64). Ask the worker to trace
  every failure of a known limitation to its cause ("each traced to a `matmul`/`linear` path").
- **The final run is done by fresh workers that don't know the history** (owner decision, M2): the
  prompt names only the known limitations and forbids reading status.md §3–§4, the register, the
  CHANGELOG, issues other than the exit check and the limitation, and earlier logs, until the
  report is written. Template: [agent-prompts.md §4](agent-prompts.md#4-local-worker-final-exit-check-fresh-and-independent).
  Their findings are judged by the lead, and settled ones (an old log entry, a deliberate crash of
  an earlier verification) are explained in the results comment.
- **Fixes after the final run that change no computation** (tests, docs, a CLI text) get a short
  check on both systems instead of a full rerun (#120, #121).
- **No technical debt into the next milestone** (owner, M2): every finding of the exit check is
  investigated and fixed or settled by an owner decision before the milestone closes. Only
  limitations the owner explicitly accepts (#64) stay open.

### 8.7 Upstream (Burn and CubeCL) findings

M1 found 18 problems in Burn 0.22.1 / CubeCL 0.11.3 / cubek 0.3.1, and two in GPU drivers. They are
all numbered in the [upstream findings register](upstream-findings.md) (M1-1 … M1-20). The rules that came
out of it:
- **A bug or gap at the edges** (NaN, overflow, out-of-range indices, special values, half-precision
  accumulation) is handled in `polypous-backend` so the spec holds on every backend: explicit masks,
  host fallbacks or f32 compute. Each one is documented in `ops/mod.rs` and status.md §4, with the
  numbers that showed it was needed and a negative check.
- **A precision or design choice that upstream should change** (TF32 for f32 `matmul`, #64) is not
  worked around (owner decision in M1). The spec and tolerances stay as they are, the failing tests
  keep failing on the affected device, and status.md §4 records it until a Burn upgrade fixes it.
- Workers list every Burn finding under "Decisions" in their PR with a reproduction. The owner, a
  Burn contributor, follows them up upstream with a separate agent; the lead writes that agent a
  hand-off prompt (findings, reproduction on a Burn fork, expected semantics with a PyTorch
  reference, suggested fix, one issue and one PR per finding) and **follow-up prompts** for new
  findings, because the first prompt is already in use. These prompts live outside this repository.
  - **The upstream agent only gets bugs, oversights and clear mistakes in Burn, CubeCL and cubek**
    (owner rule, 2026-11-30). Quirks and design choices there (M2-1, M2-2, M2-4, M2-5, M2-7, M2-10,
    M2-12, M0-7), and findings in other projects (Mesa, the Vulkan loader, GPU drivers: M0-6, M0-9,
    M2-9, M2-13, …), are handled in Polypous and documented in the register and status.md §4, but not
    handed off. Classify each finding when it enters the register; when unsure, ask the owner.
  - **One batch per milestone** (owner rule, 2026-12-16): the owner passes a milestone's findings to
    the upstream agent in one batch once the milestone is done (M2's, M2-3, M2-6, M2-8 and M2-11, on
    2026-12-16; M3's at the end of M3). The lead keeps the milestone's hand-off prompt current until
    then.
- **The lead keeps the [register](upstream-findings.md) current:**
  - every finding gets the next ID of its milestone when it is reported, in the same PR or the next
    docs PR;
  - hand-off prompts refer to those IDs;
  - the upstream agent's reports (issue and PR links, fixed versions) go into the "Upstream" column.
  - The register file may link upstream, but the PR that changes it, its commits and the squash
    message name findings **by register ID only**, with no upstream link or reference
    (AGENTS.md, "Nothing outside Polypous on GitHub"). PR 96 described its register update with
    phrases such as "fix <upstream PR link>"; GitHub read them as closing keywords and closed
    two upstream PRs when PR 96 merged, and every linked item got a backlink to Polypous (owner
    rule since 2026-11-23).

  A finding found in M1 was missed in a hand-off because the findings were only described in prose.
  The register's IDs make each hand-off checkable against the list.
- Never loosen a tolerance or skip a test to get around a Burn bug.

### 8.8 Owner preferences (M1, M2, M3)

- **One task at a time,** and each new task starts on the owner's signal ("start the next task").
- **Merges only after the owner's explicit go** for that PR. Say what you verified and ask.
- Present decisions as options with a recommendation; record the owner's answer in the PR
  description or the spec. Small choices the lead can make itself are listed under "Decisions".
- Don't start sessions, file issues outside the task's needs, or change the roadmap without being
  asked (ONNX import stays under "Later", owner decision in M1).
- Dependabot alerts: all three open ones are ignored (owner decision, 2026-12-29; status.md §4).
- **M2:**
  - No technical debt carried into the next milestone (§8.6).
  - Final exit checks by fresh, independent local workers (§8.6).
  - When unsure, investigate first and decide second (two-phase tasks, §8.1).
  - Specs over convenience: when a spec asks for something no test does, add the test (#120)
    rather than drop the sentence; when the spec's promise is wrong, correct it in the same PR
    (#118 corrected placement.md and register M0-7).
  - The owner manages worker sessions (archiving) and the local logs.
  - The PR footer is the harness's generic footer (§5, §8.5); the owner may ask the lead to post a
    comment.
- **M3:**
  - Every task of the milestone is filed as an issue as soon as the plan is approved, and kept
    current as the work brings insights (§8.1, "Lead").
  - Owner decisions that later tasks build on are recorded in one issue body (M3: the spike #129,
    "Owner decisions for M3") and named in each task's issue.
  - One worker per task; a worker is reused only for follow-ups and fixes of its own task, within
    the milestone (§8.1, "One worker per task").
  - **Model files' sources (owner decision, 2026-12-12):** Hugging Face models (safetensors,
    `config.json`, tokenizer files) come only from the publisher's official repository, never from a
    copy in another repository, even a byte-identical one. When a task needs a gated repository
    (Llama 3, Gemma 2), it runs locally on the owner's machine with the owner's token; cloud workers
    list it under "Not verified". GGUF models may come from community conversions.
  - **Inference stays model-agnostic** (ADR-0016): model-specific data only from the model files or
    the model's `.polyp`.
