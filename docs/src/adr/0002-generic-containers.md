# ADR 0002: Generic owning containers

Status: Accepted

## Context

Dense storage and access are useful across scalar types. The first numerical
algorithms use `f64`, while future scalars may be non-`Copy` or require different
arithmetic and precision rules.

## Decision

Provide owning `Matrix<T = f64>` and `Vector<T = f64>` without container-wide
numeric, `Copy`, or `Clone` bounds. Dimensions are determined at construction
and remain fixed in v0.1. Elements may be changed explicitly. Zero dimensions
are valid and preserve shape metadata.

Keep storage private and initially contiguous, with row-major matrices.
Constructors establish shape consistency. Future borrowed read-only and mutable
views have distinct public types.

## Rationale and consequences

Generic storage supports additional scalars without replacing the base
containers. Numerical methods still require operation-specific capabilities
and accuracy contracts. Logical access, traversal, complexity, and any
documented borrowing guarantees constrain future storage changes.

Separate view types make ownership and mutation visible. The
[architecture](../architecture.md) defines the representation boundary.
