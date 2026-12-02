# Benchmarking

## Benchmark coverage

Provide a reproducible benchmark for each algorithm and analyze performance
regressions. Use deterministic inputs and representative sizes. Record the
operation, shapes, seed or fixture, scalar precision, and any input properties
that materially affect runtime, such as conditioning in a solver workload.

The main benchmark measures the complete public call, including result
allocation. Prepare input buffers and check correctness outside the timed
region. For example, time the one-shot solve with an existing matrix and
right-hand side so the timed call includes factorization and allocation of
the result. A separate reuse benchmark may time a solve with factors prepared
before measurement. Label each scenario by the work it measures.

Use an optimized benchmark profile. Repeat measurements and record the
environment and observed variability alongside the results. CI may report
timing changes for investigation. Enable automatic time thresholds only after
measurements have stabilized and the threshold has been calibrated for the
runner. [Cargo bench](https://doc.rust-lang.org/cargo/commands/cargo-bench.html)
and [Criterion FAQ on CI variability](https://github.com/bheisler/criterion.rs/blob/master/book/src/faq.md).

## Comparing implementations

Compare changes with prior versions on equivalent workloads. Compare against
appropriate external implementations through development tooling. For a
comparison, record and align:

- The operation, input values, shapes, precision, and required output accuracy.
  Check each implementation's output outside the timed region.
- The effective input and output layouts and strides. Account for any layout
  conversions performed as part of the measured public call.
- The CPU, thread count, compiler and library versions, build profiles, and
  relevant optimization settings such as target CPU and SIMD features.
- The scope of timed work, including allocation, copies, buffer initialization,
  and reusable setup. A preallocated or in-place reference path can be
  measured as a labeled additional scenario when its allocation scope differs.

Report differences in semantics or work when equivalence cannot be achieved.
Benchmarks are evidence about the stated workload and environment. Performance
changes must preserve the [numerical contract](numerics.md) and pass the
[correctness tests](testing.md). The benchmark harness, reference libraries,
and performance threshold policies are tracked in
[open decisions](open-decisions.md).
