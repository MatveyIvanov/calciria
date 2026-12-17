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
The remaining decisions below belong to numerical operations and release
tooling.

## Before the affected API is implemented

| Area | Decision required | Existing constraint |
| --- | --- | --- |
| Error API | Numerical error types, payloads, and operation-specific validation precedence | [Structural error enums](container-api.md#structural-errors) and [allocation errors](container-api.md#allocation-errors); public enums are non-exhaustive |
| Basic numerical kernels | Accumulation strategy for matrix and matrix-vector multiplication; accuracy expectations and difficult input classes | `f64` computation and a documented numerical contract |
| LU and solve | Permutation convention, zero/near-zero pivot policy, diagnostics, singular-factor construction versus solve failure, empty systems, exact failure stages | Partial pivoting; finite-input checks; owned reusable factors; square solve |
| Algorithm references | Operation-specific references, justified error measures and tolerances | Reproducible fixtures and numerical assertion helpers under the [testing policy](testing.md) |

An empty container is valid independently of the decision on solving an empty
system. Allowing non-finite elements in a container does not require the solver
to accept them. Producing finite outputs does not establish accuracy on every
ill-conditioned input.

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
