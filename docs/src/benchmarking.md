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
[correctness tests](testing.md).

## Tooling and compiler support

Criterion 0.7.0 supplies the harness and statistical estimates. nalgebra 0.33.3
is the external comparison implementation. Both are pinned development
dependencies in `Cargo.toml`; `Cargo.lock` pins the transitive dependencies.
The library has no runtime dependencies. Criterion uses only its
`cargo_bench_support` feature; nalgebra uses `std`. Criterion's optional Rayon
and plotting features and nalgebra's optional macros are disabled.

Criterion 0.7.0 declares Rust 1.80 support; nalgebra 0.33.3 does not declare an
MSRV. The locked test and benchmark builds on Rust 1.85 establish compatibility
for this repository. Run those checks when updating either dependency.
[Criterion manifest](https://raw.githubusercontent.com/criterion-rs/criterion.rs/0.7.0/Cargo.toml),
[nalgebra manifest](https://raw.githubusercontent.com/dimforge/nalgebra/v0.33.3/Cargo.toml)

## Workloads

`benches/containers.rs` compares indexed scans of `Vector<f64>` and
`nalgebra::DVector<f64>` at lengths 16, 1,024, and 65,536. Element `i` is
`(i % 16) as f64`. Both inputs are contiguous and prepared before timing. The
measured loop reads each element through public indexing and accumulates a
scalar checksum; it performs no allocation. Both checksums are verified before
measurement against `length / 16 * 120`, an exactly representable integer for
these sizes. Inputs pass through `std::hint::black_box` in the timed closure.

With `linalg`, the same target adds the following numerical cases from
`benches/support/initializers.rs`, comparing each operation with nalgebra:

| Operation | Baseline sizes | Timed work |
| --- | --- | --- |
| Zero vector | 16, 1,024, 65,536 elements | Public initialization, including allocation |
| Zero matrix | `32 x 32`, `256 x 256`, `32 x 256`, `256 x 32` | Public initialization, including allocation |
| Identity | Dimensions 32 and 256 | Public initialization, including allocation |
| Owned transpose | `32 x 32`, `256 x 256`, `32 x 256`, `256 x 32` | Public transpose, including result allocation |

Calciria matrices use row-major storage; nalgebra matrices use column-major
storage. The transpose input at `(row, col)` is
`(row * cols + col) as f64 * 0.125 - 17.0`. Both libraries receive matching
logical inputs in native storage before timing. The nalgebra row-input
conversion is outside the measurement. Checks inspect logical coordinates,
including the unchanged inputs, and compare both outputs with the independent
coordinate formula. Initialization checks use exact analytical values and
verify the positive sign of zero. These inputs and outputs need no tolerance.

Calciria measurements include shape/layout checks and fallible reservation;
nalgebra's allocating constructors use its own allocation policy. Both paths
measure the complete public operation and produce owned outputs.

For allocating operations, use `iter_batched` with immutable inputs prepared
outside timing and return the owned output from the timed closure. Criterion
0.7 drops returned outputs after the measured interval. Keep the same timing
scope and batch policy for both implementations. The current numerical cases
use `BatchSize::NumIterations(16)`, holding at most 16 outputs per batch: 8 MiB
of result elements at the largest specified size, plus allocator and harness
overhead. Batch bookkeeping is part of the measured interval; output
destruction is outside it. Record input-copying or layout
conversion when a case requires it.
[Criterion timing loops](https://docs.rs/criterion/0.7.0/criterion/struct.Bencher.html)

### Approximate comparison

`benches/support/comparison.rs` uses vector lengths 16, 1,024, and 65,536,
and matrix shapes `32 x 32`, `256 x 256`, `32 x 256`, and `256 x 32`.
Inputs cycle through the exactly representable integers 1 through 16.
Relative-comparison inputs multiply each value by `1 + 1/1024`, with absolute
tolerance zero and relative tolerance `1/512`; mismatches multiply the selected
value by two. Cases cover equal values, a full relative-comparison scan, and
mismatches at the first and last logical coordinates. Those coordinates have
matching scan positions in both native storage layouts. Throughput counts
visited pairs. Construction, layout conversion, tolerance validation, and
correctness assertions occur outside timing; the complete public comparison
call is measured without allocation.

nalgebra 0.33.3 provides inherent `relative_eq`, delegating to approx 0.5.1.
It multiplies the scale by the relative tolerance; Calciria divides the
difference by the scale. These formulations can disagree at floating-point
boundaries. The benchmark inputs use normal finite values comfortably
separated from those boundaries, with independently known expected results.
See the [comparison contract](comparison.md) for Calciria's evaluation order.

### Element-wise arithmetic

Arithmetic benchmarks use vector lengths 16, 1,024, and 65,536, and matrix
shapes `32 x 32`, `256 x 256`, `32 x 256`, and `256 x 32`. For logical flat
index `i`, let `k = i % 64`: the left value is `(2k - 63)/16`, the right value
is `(3k + 1)/8`, and the scale factor is `-1.5`. Independent exact expectations
for addition, subtraction, and scaling are `(8k - 61)/16`, `(-4k - 65)/16`, and
`(189 - 6k)/32`. Checks inspect every logical coordinate and verify unchanged
inputs. Construction, layout conversion, and validation are outside timing.
Both libraries use batches of 16 and return owned outputs whose destruction
occurs outside timing.

Calciria includes fallible allocation and shape checks. nalgebra uses its
allocation policy; borrowed scalar multiplication clones into owned storage
before multiplying, and that copy remains inside its measured public call.
The [arithmetic contract](arithmetic.md) defines Calciria's behavior.

### Dot product and Euclidean norm

`benches/support/reductions.rs` uses lengths 16, 1,024, and 65,536. Each
measurement executes the full public scalar reduction, without allocation.
Inputs, independent reference checks, and any observations of other
implementations are prepared outside timing. Both libraries use Criterion's
`iter` loop with inputs passed through `black_box`.

The common-domain cases compare Calciria's default and explicit alternative
with nalgebra. Cases named `calciria` measure the default public calls.
`calciria_uncompensated` calls `dot_using` with `Uncompensated`;
`calciria_unscaled` calls `norm_l2_using` with `Unscaled`. Both input references
and the explicitly selected enum pass through `black_box`, so these cases
include runtime strategy dispatch.

The common-domain inputs are:

| Case | Input formula | Analytical reference |
| --- | --- | --- |
| Positive dot | `k = i % 16`, `a_i = (k+1)/8`, `b_i = (k+2)/4` | `51n/16` |
| Signed dot | `a_i = (2k-15)/8`, `b_i = (k+1)/4` | `85n/64` |
| Constant norm | Every element `0.5` | `sqrt(n)/2` |
| Varied norm | Repeat `[1/8, -1/4, 1/4, -1/2]` | `5sqrt(n)/16` |

All these references and outputs are exactly representable at the selected
lengths and are checked with zero tolerance. Calciria performs compensated
accumulation for `dot` and running-scale accumulation for `norm_l2`. The
pinned nalgebra implementation uses multiple uncompensated dot accumulators
and computes its norm as the square root of the squared norm. Timings on this
shared accuracy domain therefore still include different numerical safeguards.
[nalgebra 0.33.3 dot source](https://github.com/dimforge/nalgebra/blob/v0.33.3/src/base/blas.rs),
[nalgebra 0.33.3 norm source](https://github.com/dimforge/nalgebra/blob/v0.33.3/src/base/norm.rs)

Additional Calciria-only measurements cover cancellation and extreme scales.
The cancellation input repeats `[2^54, 1, -2^54, 0]` against ones, with exact
result `n/4`. Constant huge (`H = 2^600`) and tiny (`T = 2^-600`) norm inputs
have exact representable references `H * sqrt(n)` and `T * sqrt(n)` at the
selected lengths. A mixed norm alternates `H` and `-T`; its reference is
`H * sqrt(n/2)`. Tiny components change this norm by less than `2^-2400`
relatively, so the check allows `2 * f64::EPSILON` in
`abs(actual / reference - 1)` for root/reference and metric rounding.

The harness prints untimed nalgebra and explicit-alternative observations
for these difficult inputs.
They are not paired speed comparisons: an implementation that loses a small
contribution or returns infinity or zero instead of a representable finite
norm is doing numerically different work. The
[reduction contract](vector-reductions.md) specifies Calciria's guarantees and
limits.

### Matrix and matrix-vector products

`benches/support/products.rs` measures complete allocating calls for both
Calciria accumulation choices and pinned nalgebra 0.33.3. Matrix workloads
use `(m,k,n)` shapes `(4,4,4)`, `(24,40,16)`, and `(128,128,128)`.
Matrix-vector workloads use `(m,k)` shapes `(4,4)`, `(32,64)`, and `(256,256)`.
Labels `calciria` and `calciria_uncompensated` measure the default method and
explicit `Uncompensated` variant. Explicit enums and input references pass
through `black_box`, including runtime strategy selection.

Zero-based logical inputs are `A[r,j] = (r+j-3)/8`,
`B[j,c] = (2j-c+1)/16`, and `x[j] = (2j+1)/16`. Define `a=r-3`, `b=1-c`,
`S1=k(k-1)/2`, and `S2=k(k-1)(2k-1)/6`. Each independent matrix-product
reference is `[kab + (2a+b)S1 + 2S2]/128`; matrix-vector references use `b=1`.
The absolute sum of integer product numerators stays below `2^26` in these
workloads. All products, partial sums, and outputs are exactly representable,
so every output is checked with zero tolerance outside timing. Input
preservation is checked there as well.

Inputs have matching logical values in each library's native layout:
row-major for Calciria and column-major for nalgebra. Input construction and
layout conversion are outside timing; output allocation and computation are
inside. Results retain each library's native output layout. This compares
complete native operations with different traversal and layout costs.
`iter_batched` with `NumIterations(16)` drops returned outputs outside timing,
retaining at most 2 MiB of matrix output elements or 32 KiB of vector output
elements at once. Throughput counts scalar product terms (`mkn` or `mk`),
not floating-point instructions.

For the rectangular and larger dynamic matrix products, nalgebra dispatches
to matrixmultiply's packed multiplication kernel. Its packing allocation and
copies are part of the measured public call. Small products and matrix-vector
products use nalgebra's column-wise fallback. Calciria traverses input rows
and columns directly and allocates output storage only. Both libraries execute
single-threaded with the selected dependency features; these cases include
algorithm and layout differences as well as accumulation safeguards.
[nalgebra 0.33.3 multiplication](https://github.com/dimforge/nalgebra/blob/v0.33.3/src/base/blas_uninit.rs)

### Reusable LU factorization

`benches/support/lu.rs` compares complete strict `Matrix::lu_using(NonZeroPivots)` calls with
nalgebra 0.33.3 at dimensions 4, 32, and 128. Each call creates an owned
reusable factorization; factor extraction and solving are not timed.
Both paths preserve their input: nalgebra's input clone is inside the timed
closure, as is Calciria's internal factor copy. Native row-major Calciria and
column-major nalgebra inputs and their layout conversions are prepared outside
timing. `iter_batched` with `NumIterations(16)` returns the factors and drops
them outside timing. At dimension 128, each implementation retains at most
2 MiB of factor elements per batch, plus permutations, allocator, and harness
overhead. Neither path precomputes factors or reuses their output buffers.

The deterministic dense inputs are constructed from analytical triangular
factors. With zero-based indices, the unit lower factor has strict-lower
numerators `[-2,-1,1,2][(3r+c) % 4]` over 512. The upper factor has diagonal
two and strict-upper numerators `[1,-2,2,-1][(r+3c) % 4]` over 512.
An integer sum of numerator products constructs `B = L*U`, then one exact
conversion gives each input entry. The `diagonally_dominant` case uses `B`;
`row_reversed` reverses its rows and requires exactly `n/2` row exchanges.
All trailing updates remain dense, including swaps of prior lower entries.

Every off-diagonal factor magnitude is at most `1/256`. For these sizes,
the diagonal magnitude of `B` is at least `2 - n/65536`; the sum of absolute
off-diagonal entries in a row is at most `3n/256 + n*n/65536`, which is smaller.
Each elimination pivot is uniquely largest: its magnitude is two, while
remaining entries in that pivot column have magnitude at most `1/128`.
The inputs therefore stay far from zero-pivot and range failures. They are
bounded, well-conditioned workloads: `||L-I||_inf < 1/2` and
`||U-2I||_inf < 1/2` give `cond_inf(B) < 5`; row permutation preserves it.

Before timing, each implementation's extracted factors and permutation are
checked against these analytical expectations, and independent scalar loops
check `P*A = L*U`. Both original inputs are checked coordinate by coordinate.
The error budget is zero: pivots are exactly two, multipliers are dyadic,
and products, updates, and reconstruction sums are multiples of `2^-18`
with absolute numerator sums below `2^20`. These operations and nalgebra's
reciprocal multiplication by `1/2` are exact on this domain. The checks do
not use production multiplication or approximate comparison as an oracle.

Calciria additionally performs finite-input and intermediate-arithmetic
checks, fallible reservations, and strict computed-zero-pivot rejection. It
forms multipliers by direct division. nalgebra uses its allocation policy,
reciprocal multiplication, and permits zero pivots in its factorization.
The benchmark compares the common finite, nonzero-pivot accuracy domain;
it does not compare invalid-domain speed or imply equal failure semantics.
See the [LU contract](lu-solve.md) for the numerical safeguards included in
Calciria's timings. The alternate general factorization policy is not timed.

## Running and retaining measurements

Build and run the correctness checks for the benchmark workloads without
collecting timing samples:

```sh
cargo bench --locked --no-default-features --bench containers -- --test
cargo bench --locked --features linalg --bench containers -- --test
```

The minimal configuration runs six indexed-scan cases. Enabling `linalg` adds
26 initialization and transpose cases, 56 approximate-comparison cases,
42 arithmetic cases, 48 vector-reduction cases, 18 matrix-product cases, and 12 LU-factorization
cases (208 cases in total).
Both configurations run in the
existing compiler/platform CI matrix, including
the MSRV. Regular CI does not collect timing measurements or gate on elapsed
time.

On an otherwise idle machine, collect a baseline and compare another revision
using the same toolchain, hardware, flags, and workload:

```sh
cargo bench --locked --features linalg --bench containers -- --noplot --verbose --save-baseline before
cargo bench --locked --features linalg --bench containers -- --noplot --verbose --baseline before
```

Use the optimized Cargo `bench` profile. The default configuration uses no
custom target-CPU flags and executes the workload sequentially. Run at least
three independent repetitions. Use distinct `--save-baseline` names for retained
runs. Repeated `--baseline` comparisons overwrite the `new` sample directory;
copy each result before the next comparison. Retain the command, source commit, lockfile,
`rustc -Vv`, Cargo version, CPU model, OS, enabled features, profile overrides,
and compiler flags. Report the estimates and their confidence intervals,
standard deviation, and variation between repetitions. A detected difference
is a result to investigate, not an automatic acceptance threshold.

Criterion writes raw samples and estimates under `target/criterion`, or the
`criterion` subdirectory of a custom Cargo target directory. `CRITERION_HOME`
overrides this location. Preserve that directory, including named
baselines, alongside the environment details. The manually dispatched
`Benchmarks` workflow runs three repetitions on `ubuntu-24.04` with the pinned
toolchain and the `linalg` feature. It uploads samples, console output,
lockfile, workflow configuration, compiler and CPU information as an artifact
retained for 30 days. Hosted-runner measurements are exploratory because the
hardware and load can differ between runs. Preserve release baselines with
release artifacts before the temporary artifact expires.
