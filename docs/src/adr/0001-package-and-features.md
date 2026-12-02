# ADR 0001: Package and feature boundaries

Status: Accepted

## Context

Numerical domains need a shared foundation, while consumers need control over
the capabilities included in a build. Independent algorithms should be able
to reuse the same containers and validation rules.

## Decision

Use one library package with modules and additive Cargo features. Keep the
default feature set empty. Generic containers and structural operations are
always available; `linalg` enables the v0.1 numerical capabilities. New domains
receive appropriate opt-in features.

Use the Rust standard library without third-party runtime dependencies.
Development, testing, benchmarking, and documentation tools may use third-party
dependencies.

## Rationale and consequences

One package provides a single public compatibility boundary and lets internal
modules evolve together. Features control compilation while preserving shared
types. Feature unification requires all supported combinations to have
compatible semantics. Minimal and `linalg` configurations need separate checks.

A future split into packages requires an explicit migration review, including
public paths, features, and dependency policy. See the
[architecture](../architecture.md).
