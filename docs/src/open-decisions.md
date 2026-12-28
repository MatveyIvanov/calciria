# Open decisions

The architectural baseline fixes the boundaries and requirements below, while
leaving detailed contracts to be completed before their implementation.
Resolve an item by specifying the contract, adding the necessary examples and
tests, and updating the relevant API or numerical contract. Use an ADR for
new or changed shared architectural principles under the
[scope policy](adr/index.md#scope).

Construction, access, dimension queries, structural errors, and buffer
allocation are specified in the [container API contract](container-api.md).
Compile-fail checks, reference fixtures, and numerical assertion helpers follow
the [testing policy](testing.md). The [benchmarking guide](benchmarking.md)
specifies the harness, reference library, workloads, CI checks, and retention.
The [initialization and transpose contract](initialization.md) specifies those
methods, their error types, validation order, and exact reference checks.
The [approximate comparison contract](comparison.md) specifies tolerances,
floating-point evaluation, shape checks, and comparison errors.
The [arithmetic contract](arithmetic.md) specifies element-wise addition,
subtraction, scaling, and their domain-specific errors.
The [vector reduction contract](vector-reductions.md) specifies dot-product
accumulation, Euclidean-norm scaling, explicit algorithm selection, exceptional
values, and accuracy limits.
The [matrix-product contract](matrix-products.md) specifies matrix and
matrix-vector multiplication, accumulation choices, empty dimensions, and
result allocation errors.
The [LU and solve specification](lu-solve.md) defines public numerical error
schemas, pivot states, validation order, empty systems, typed residual
checking, and ownership recovery. The [verification contract](lu-verification.md)
provides independent reference cases and operation-specific error measures.
Implementation status is tracked in the [scope](overview.md).
The remaining decisions below concern publication and future extensions.

## Before implementation infrastructure is finalized

| Area | Decision required |
| --- | --- |
| Documentation | Published API/manual cross-links |

## Before publication

- Choose publication destinations for the crate and docs.
- Resolve all contract decisions used by the implemented release scope.
- Establish the release procedure and migration guide convention.

## When extending the architecture

New scalar types require operation-level capabilities and a precision model.
Borrowed views require lifetime, aliasing, traversal, and mutation contracts.
Output-buffer methods require shape, aliasing, and failure-state guarantees.
Parallel execution requires an explicit mode and numerical reproducibility
rules. New feature combinations require a scalable verification strategy.

These decisions belong to the extension that introduces them. Keep the
existing public contracts explicit so that future work can reuse them.
