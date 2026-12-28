# ADR 0005: Reusable LU factorization

Status: Accepted

## Context

Applications may solve several systems with the same matrix and different
right-hand sides. Recomputing a factorization for every solve duplicates work.

## Decision

Use LU with partial pivoting for the v0.1 square nonsingular solve. Return an
owning factorization object that preserves the source matrix and can solve
compatible vector right-hand sides. Provide a one-shot matrix solve that uses
the same factorization and solve implementation and returns an owned vector.

## Rationale and consequences

Owning factors support reuse independently of the source matrix's lifetime
and later mutation. One implementation keeps the numerical behavior of the
convenience and reusable paths aligned. Benchmarks must distinguish one-shot
solve, factorization, and reuse workloads.

The factorization type guarantees the checks performed by construction;
its existence does not certify conditioning. The [LU and solve
specification](../lu-solve.md) defines pivot states, zero-pivot handling,
failure stages, diagnostics, empty systems, and optional residual checking.
These operation-level details follow the type-driven design and numerical
verification principles.
