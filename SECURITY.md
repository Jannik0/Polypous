# Security Policy

## Reporting a vulnerability

Please report security problems **privately**, through GitHub's private vulnerability reporting:
[Report a vulnerability](https://github.com/Jannik0/Polypous/security/advisories/new) (on GitHub:
Security, Report a vulnerability). Don't open a public issue, pull request or discussion for one.

Include what you can:

- the affected version (a commit of `main`) and the platform, backend and device;
- the input that triggers it (a model file, `.polyp` file, graph or tokenizer file), or how to
  build one;
- what happens (crash, panic, hang, memory use, wrong file access) and what you expected.

Polypous has a single maintainer, so these are targets, not guarantees:

- an acknowledgment within **7 days**;
- an assessment (whether it is a vulnerability, and how severe) within **30 days**;
- no fixed deadline for the fix. You hear when it is planned and when it lands, and you are
  credited in the advisory if you want to be.

## Supported versions

Polypous is before 1.0 and has no releases yet. Only the latest `main` is supported; fixes land
there.

## Scope

Polypous treats model files, `.polyp` files and graphs as **untrusted input**
([AGENTS.md](AGENTS.md), "Hard rules"). In scope, among others:

- a crash, panic, hang, unbounded memory use or memory-safety problem caused by a crafted GGUF,
  safetensors, `.polyp`, graph or tokenizer file;
- a way to run code from a `.polyp` file, which must be data only
  ([ADR-0006](docs/adr/0006-polyp-files-are-data-only.md));
- a file read or written outside what the caller asked for;
- a problem in the device prober and its isolation ([ADR-0013](docs/adr/0013-crash-safe-device-probing.md)).

Out of scope:

- problems in Burn, CubeCL, wgpu, GPU drivers or other dependencies themselves. Please report them
  to their projects; Polypous tracks those that affect it in its
  [upstream register](docs/upstream-findings.md), and works around them where it can. A Polypous
  problem that a dependency's behavior makes possible is in scope;
- the developer tools in `tools/` (reference generators, CI scripts), which run only on trusted
  input;
- results that are numerically wrong without a safety impact: please open a normal issue.

## Disclosure

A fix is published together with a GitHub security advisory. Please keep the details private until
then, or until we agree on a date.
