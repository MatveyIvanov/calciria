# ADR 0009: Toolchains and compatibility

Status: Accepted

## Context

Consumers need an explicit compiler support policy and predictable upgrades.
Numerical behavior and platform support are part of the public contract.

## Decision

Use stable Rust with a pinned development toolchain and explicit MSRV. Verify
compatibility with the MSRV and current stable Rust. Support selected 64-bit
Linux, macOS, and Windows targets with CI.

Preserve source and documented behavioral compatibility within `0.1.x`.
Breaking changes require the next minor series, starting at `0.2.0`, a
changelog, and migration instructions. Record shared architectural changes
under the [ADR scope policy](index.md#scope). Routine API changes follow the
compatibility and documentation requirements.

## Rationale and consequences

A stable compatibility series lets consumers upgrade without redesigning
their use of the library. Public numerical, feature, and resource guarantees
receive the same scrutiny as signatures. General bitwise reproducibility is
not part of that contract.

The [development workflow](../development.md) records the current compiler
versions, CI targets, and required checks.
