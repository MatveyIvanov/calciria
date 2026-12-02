# Testing

## Test-driven development

1. Define the public contract and choose a reference and error measure for any
   numerical result.
2. Write a test that fails for the intended missing or incorrect behavior.
3. Implement the behavior and verify that the test passes.
4. Refactor and rerun the affected tests.

Every functionality change requires unit tests. Cover the main public
scenarios through integration tests that depend only on public APIs and through
executable rustdoc examples. Use compile-fail tests for prohibited API uses and
verify that the corresponding allowed uses compile. Give reproducible defects
a regression test that captures the relevant input and contract.
[Cargo test](https://doc.rust-lang.org/cargo/commands/cargo-test.html)

## Numerical tests

- Use an independent reference for every algorithm. Use analytical results
  and independent reference comparisons for decompositions and solvers. A
  reference may be precomputed at higher precision or provided by an external
  implementation through development tools. Record the reference's assumptions
  when they affect interpretation.
- Cover ordinary cases, representative shapes and scales, and difficult inputs.
  Include documented invalid-input behavior. Verify both structural errors and
  the specified treatment of non-finite values. For example, an arithmetic
  operation can return an infinite result, while a solve with a non-finite
  input must return an error.
- Select an error measure and justify tolerances against the reference,
  precision, and scale of the problem. Justify tolerance changes with numerical
  evidence. Do not loosen a tolerance solely to make a failing test pass.
- Use properties that remain meaningful under floating-point rounding. Test
  shape and index mappings exactly. For numerical identities, bound the input
  domain and allow for rounding. A metamorphic test can transform the input
  and compare the resulting change with the mathematically expected change.
- For LU, check reconstruction with the appropriate permutation and compare
  the solve against an independent reference. Include well-conditioned and
  poorly conditioned examples. For the latter, evaluate residual and forward
  error separately and use expectations appropriate to the input's
  conditioning. See [numerical contracts](numerics.md).
- For future iterative methods, cover convergence and failed termination as
  defined by the algorithm. Where a convergence order is part of the contract,
  test it over a range in which the method's approximation error can be measured.

Use fixed fixtures or reproducible generated cases for required checks. Record
the seed or retain a minimal failing input so a generated failure can be replayed.
Expand generated tests or fuzzing when a domain warrants broader input coverage.
Retain actionable findings as regression cases.

## CI coverage

The v0.1 test matrix must exercise the minimal configuration and `linalg`.
Cover the supported 64-bit Linux, macOS, and Windows platforms and verify
compatibility with the MSRV and current stable Rust. Required tests gate changes.
See the [development workflow](development.md) for the toolchain, local
commands, and CI requirements. The [open decisions](open-decisions.md) track
test tooling needed for the planned API.
