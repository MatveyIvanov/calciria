# Open decisions

The architectural baseline fixes the boundaries and requirements below, while
leaving detailed contracts to be completed before their implementation.
Resolve an item by specifying the contract, adding the necessary examples and
tests, and updating the relevant documentation. Use an ADR for substantial
architectural or public-contract changes.

## Before the affected API is implemented

| Area | Decision required | Existing constraint |
| --- | --- | --- |
| Construction and access | Public names and signatures, accepted input forms and their ordering, checked mutable access | Generic owning containers; fixed dimensions; logical indexing; `Result` for checked failures |
| Shape validation | Checked dimension product, capacity limits, error data and validation order | Buffer length and shape must agree; zero dimensions preserve shape |
| Allocation | Which allocation failures are recoverable and whether any operation provides fallible reservation guarantees | Operations return new owned outputs; `Result` alone makes no allocation guarantee |
| Error API | Enum boundaries, variants, payloads, and failure precedence when several conditions are invalid | Domain-specific structured errors; public enums are non-exhaustive |
| Approximate comparison | Finite-value formula, tolerance domain and representation, invalid-tolerance behavior, shape mismatch behavior | Explicit absolute and relative tolerances; special NaN and infinity rules |
| Basic numerical kernels | Accumulation/scaling strategy for dot products, multiplication, and Euclidean norm; accuracy expectations and difficult input classes | `f64` computation and a documented numerical contract |
| LU and solve | Permutation convention, zero/near-zero pivot policy, diagnostics, singular-factor construction versus solve failure, empty systems, exact failure stages | Partial pivoting; finite-input checks; owned reusable factors; square solve |
| Reference data | Independent references, analytical fixtures, justified tolerances and reproducible generation | Numerical TDD; independent reference comparisons for decomposition and solve |

An empty container is valid independently of the decision on solving an empty
system. Allowing non-finite elements in a container does not require the solver
to accept them. Producing finite outputs does not establish accuracy on every
ill-conditioned input.

## Before implementation infrastructure is finalized

| Area | Decision required |
| --- | --- |
| Test tooling | Compile-fail and generated-test tooling, versions, and placement of fixtures |
| CI coverage | Jobs for future tool-specific tests and benchmark execution |
| Benchmarks | Harness, baseline implementations and versions, representative sizes, runner and result retention |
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
