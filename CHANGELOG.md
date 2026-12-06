# Changelog

## Unreleased

### Added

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
