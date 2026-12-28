# Changelog

## Unreleased

### Added

- Typed `lu_using` policies; `lu()` and the default `Lu` type permit zero
  pivots. Select `NonZeroPivots` explicitly for strict factorization.

- Owned square `f64` LU factorization under `linalg`, with partial pivoting,
  strict and general pivot states, typed failures, factor extraction, and
  permutation iteration. Consuming pivot validation reuses the buffers and
  preserves the general factorization on failure.
- LU numerical, ownership, allocation-order, and API-restriction tests;
  allocation-inclusive benchmarks against nalgebra with analytical checks.

- A v0.1 specification for typed LU states, reusable and one-shot solves,
  explicit residual-verification policies, and recoverable verification errors.
  The specified solve and residual-checking APIs are not implemented yet.
- Independent linear-system and residual reference cases for numerical
  verification of the specified algorithms.

- Checked `matmul` and `matvec` methods with new owned outputs, typed shape and
  allocation errors, and explicit `_using` accumulation choices.

- Compensated `Vector<f64>::dot` and scaled `norm_l2` under `linalg`, with no
  allocation, explicit non-finite behavior, and typed length mismatch errors.
- `dot_using` and `norm_l2_using` with `DotAccumulation` and `NormAlgorithm`
  enums, preserving compensated/scaled defaults and exposing uncompensated
  dot products and unscaled norms.
- Independent exact-rational reduction references, certified rounded norm
  fixtures, numerical and API tests, and benchmarks against nalgebra.

- Allocating `f64` addition, subtraction, and scalar multiplication for matrices
  and vectors under `linalg`, preserving inputs and reporting typed shape and
  allocation errors.
- Independent arithmetic reference fixtures, special-value and API tests, and
  allocation-inclusive benchmarks against nalgebra.

- Element-wise `f64` approximate comparison for matrices and vectors under
  `linalg`, using explicit validated `ComparisonTolerance` values and typed
  tolerance and shape errors.
- Numerical comparison fixtures, boundary and API restriction tests, and
  full-scan and early-exit benchmarks against nalgebra.

- `f64` zero vectors and matrices, identity matrices, and owned matrix transpose
  under `linalg`, with fallible allocation and typed initialization errors.
- Exact initialization and transpose tests, feature-boundary compile-fail
  examples, and allocation-inclusive comparison benchmarks against nalgebra.

- Reproducible exact-rational reference fixtures and an assertion helper for
  operation-specific numerical error bounds.
- Criterion benchmarks comparing indexed vector scans with nalgebra, CI smoke
  checks, and a manual measurement workflow retaining samples and environment.

- Generic owning `Matrix<T = f64>` with row-wise input, validated dimensions,
  checked access, tuple indexing, element mutation, and exact shape-aware equality.
- Structured `MatrixConstructionError` and `MatrixAccessError` diagnostics,
  with tests for rectangular, empty, and boundary shapes and borrowing rules.

- Generic owning `Vector<T = f64>` with construction from `Vec<T>`, length
  queries, checked access, indexing, element mutation, and exact equality.
- Structured `VectorAccessError` diagnostics and unit, public integration,
  executable documentation, and compile-fail tests for the vector API.

- Initial Rust library scaffold with an opt-in `linalg` feature and safe-Rust
  enforcement.
- Architecture, numerical contracts, engineering guides, and ADRs.
- A v0.1 feature roadmap and the generic container API contract,
  including structured errors and fallible numerical-buffer allocation.
- A rustdoc API reference, mdBook manual, and agent entry-point instructions.
- Pinned development tools, explicit MSRV, and CI for supported platforms and
  feature configurations.
