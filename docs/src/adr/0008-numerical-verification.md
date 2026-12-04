# ADR 0008: Numerical verification

Status: Accepted

## Context

An implementation can satisfy an API signature while producing inaccurate
numerical results. Performance changes can also change rounding or omit work
that a reference implementation performs.

## Decision

Use TDD with a numerical contract before implementation: independent reference,
error measure, justified tolerances, difficult inputs, and relevant properties.
Require unit tests, main-scenario public API integration tests, executable
documentation, and compile-fail coverage for prohibited API uses.

Provide benchmarks for algorithms and analyze regressions. Compare equivalent
workloads with prior versions and appropriate independent implementations.
Main benchmarks include the public call and its result allocation. Add
automatic timing thresholds only after measurement stability is established.

## Rationale and consequences

Correctness includes structural and numerical behavior. Residual and forward
error must be interpreted using conditioning; approximate tests need evidence
for their tolerances. Benchmark results need enough environment and workload
information to reproduce and interpret them.

The [testing](../testing.md) and [benchmarking](../benchmarking.md) guides define
the implementation requirements.
