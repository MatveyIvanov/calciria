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

## Test layout and compile-fail checks

Keep unit tests beside their implementation in `src/`. Public workflow tests
live in `tests/` and use only exported APIs. Runnable examples and prohibited
uses live in rustdoc on the relevant public item, so `cargo test` runs them
with each supported compiler and feature configuration.

Use rustdoc `compile_fail` examples for borrowing, lifetime, and public API
restrictions. Each example isolates one restriction and has a compiling
counterpart. Record the expected compiler error code in the fence. Stable
rustdoc checks that compilation fails, but does not enforce that code; when
adding or changing an example, inspect the compiler diagnostic on the MSRV
and development compiler to verify the intended reason. A missing import,
syntax error, or unrelated type error is not a valid test of the restriction.
[Compile-fail examples](https://doc.rust-lang.org/rustdoc/write-documentation/documentation-tests.html#compile_fail)

## Container contract tests

Verify the [v0.1 container contract](container-api.md) with the following cases.
The allocation cases apply to operations that create output or temporary
buffers.

| Area | Required cases |
| --- | --- |
| Generic storage | Store, borrow, and replace a type without numeric, `Copy`, or `Clone` capabilities |
| Construction | Correct rectangular input order; shorter and longer input; overflow before length mismatch; spare capacity does not affect validity |
| Empty and boundary shapes | `0 x 0`, `0 x n`, `n x 0`, zero dimensions paired with `usize::MAX`, and zero-sized elements |
| Dimensions | Queries return the original dimensions or length before and after element changes |
| Checked access | First and last valid elements; each invalid axis; both axes invalid; `usize::MAX` indices; empty containers; no mutation on error |
| Indexing | Same coordinate mapping as checked access; documented out-of-bounds panics for reads and assignments |
| Borrowing | Valid read and mutation examples compile; prohibited conflicting borrows and references outliving their containers fail to compile |
| Exact equality | Equal and unequal shapes, lengths, and elements; differently shaped empty matrices; signed zeros; NaN |
| Errors | Correct variants and fields; all error types implement `std::error::Error`; downstream exhaustive matching requires a wildcard |
| Allocation | Layout rejection before reservation; zero-byte cases; typed propagation and error source; no enormous allocations or reliance on real OOM in required tests |
| Feature boundary | Structural APIs compile and behave consistently in base and `linalg` builds |

Tests of the size limit use layout validation without attempting enormous
allocations. Do not rely on an actual out-of-memory condition to make required
checks pass or fail.

## Reference fixtures and numerical helpers

Keep shared numerical assertions in `tests/support/` and reference values in
`tests/fixtures/`. `assert_error_within(error, limit)` accepts an already-computed
error measure and an inclusive bound. Both must be finite and nonnegative;
either sign of zero is accepted. Each test chooses and justifies its metric
and limit. A scalar absolute error can use `(actual - reference).abs()`;
relative errors, residuals, and scaling need definitions appropriate to their
operation. Overflow to infinity fails the assertion. This helper does not
use the library's comparison API or set its approximate-equality contract.

The rectangular transpose fixture contains a `2 x 3` row-major input and its
`3 x 2` mathematical transpose. Its source values are exact rational numbers
in `scripts/generate-reference-fixtures.py`. The generator uses Python's
standard-library `Fraction`, transposes the rational rows, and verifies that
every value converts exactly to binary64. These fixtures need zero error
tolerance because the operation only rearranges exactly representable values.
The checked-in Rust arrays can be used without Python or network access.

The comparison fixture starts from hexadecimal binary64 inputs and computes
expected Boolean results with Python's exact `Fraction` arithmetic for the
symmetric maximum formula. Original input and tolerance bits are emitted
without conversion rounding. The selected cases avoid rounding-sensitive
predicate boundaries; separate integration tests specify rounded subtraction
and division, including `1 + 2^-54` and `2/3`. Both owning containers consume
the same fixtures, with no numerical error allowance for a Boolean result.
Tests also cover special values, shape precedence, same-shaped empty
containers, local element scales, symmetry, nontransitivity, and exact
power-of-two scaling in a bounded domain.

Arithmetic fixtures use hexadecimal binary64 inputs and compute sums,
differences, and scalar products with exact `Fraction` arithmetic. Expected
finite results are rounded once to binary64 with round-to-nearest, ties-to-even,
and emitted as bits. The same six-element arrays represent rectangular matrices
and vectors. Cases include exact dyadics, rounding ties, cancellation, large
magnitudes, and subnormals. Signed-zero operands and non-finite arithmetic are
covered separately. Required numerical assertions use these independent
references, without calling production arithmetic or approximate comparison.

Vector-reduction fixtures use exact rational products for `dot` and exact
rational sums of squares for `norm_l2`. The square-root reference uses a
200-decimal-digit `Decimal` calculation to propose a binary64 value, then
certifies it by comparing the exact squared norm with the squares of the
neighboring rounding midpoints. Significand parity resolves ties to even;
`2^1024` supplies the upper neighbor at the finite range boundary. Decimal
precision alone is not the correctness criterion. Inputs and rounded
references are emitted as bits in logical vector order.

Let `u = 2^-53`. Default compensated-dot and scaled-norm checks use these
predetermined classes:

| Class | Measure and allowed error |
| --- | --- |
| Exactly representable dot products, including cancellation and subnormal sums | Zero absolute error |
| Three-term dot product with inexact positive products | Absolute error at most `8u * sum(abs(exact_products))`, plus reference rounding error; the bound is rounded upward to binary64 |
| Lost product residual | Exact rational answer is `-2^-104`; the specified separately rounded products give positive zero |
| Exact norm, such as a 3-4-5 triple or one finite element | Zero absolute error |
| Short normal-result norm fixtures | `abs(actual / reference - 1) <= (8n + 4)u` |
| Minimum-subnormal pair norm | At most one minimum-subnormal absolute error, with a finite strictly positive result |

The inexact-dot budget covers product rounding and accumulation for the
specified short positive case; reference rounding is included separately.
The normal-norm budget reserves a conservative number of rounding units per
element for division, squaring, rescaling, and addition, with additional units
for square root, final multiplication, reference rounding, and the relative
metric. Very small components in the mixed-scale fixtures are below this
budget. These are bounds for the chosen fixture classes, not universal error
bounds for all reductions. Overflow and non-finite behavior use classification
checks, including a finite mathematical dot product lost to intermediate
overflow and a norm that itself exceeds the finite result range. Bounded
sign changes and exact power-of-two scaling provide additional properties.

Explicit algorithm selections share dimension, input-preservation, empty,
and special-value checks. Default wrappers must agree with the corresponding
explicit default; NaNs are compared by classification, not payload bits.

Uncompensated dot fixtures use a separate upward-rounded budget
`gamma_n * sum(abs(exact_products)) + reference_rounding_error`, where
`gamma_n = nu / (1 - nu)` and `u = 2^-53`. This budget applies to the selected
cases with no intermediate overflow or underflow, including cancellation;
it does not require the algorithm to lose accuracy. The fixture summing
minimum subnormals multiplied by one has an independent zero-error argument.

Lengths 0 through 17 and 31, 32, and 33 exercise all accumulator tails using
`a_k = k/4`, `b_k = (2k-1)/8`, with exact dot reference
`(2 * sum(k^2) - sum(k)) / 32`. All products and partial sums are exact in this
bounded domain. For norms of `x_k = +/-k/4`, the exact squared norm is
`sum(k^2)/16`; its independently certified rounded square root has zero
allowed error for `Unscaled`, since squares and sums are exact. Ordinary
non-exact norms reuse their own certified references and budgets. Extreme
unscaled norms have separate expected infinity/zero classification tests.

Matrix-product fixtures compute each row-column sum with exact `Fraction`
arithmetic from hexadecimal binary64 inputs. Each mathematical result is
rounded once to binary64; per-output absolute bounds are rounded upward.
Every fixture column also supplies an independently expected matrix-vector
product. References never call the production reduction kernels.

The rectangular dyadic, normal-small, normal-large, and subnormal classes
have exactly representable products and partial sums, so both modes require
zero error. Compensated cancellation cases also require zero error, including
mixed `2^500` and `2^-500` contributions. For the positive three-term inexact
class, compensation allows `8u * sum(abs(exact_products))` plus reference
rounding. Uncompensated inexact and cancellation cases use `gamma_3` plus
reference rounding under the normal-arithmetic assumptions above. Separately
rounded product residuals, overflow, and underflow have their own expectations.

Bounded rectangular properties use inner lengths 0 through 17 and 31, 32, 33:
`A[r,k] = s_r * k/4`, `B[k,c] = t_c * (2k-1)/8`, with `k` starting at one,
`s = [1,-2,3]`, and `t = [1,-1,2,4]`. The independent output is
`s_r * t_c * (2 * sum(k^2) - sum(k)) / 32`. Products and partial sums are
exact multiples of `1/32` with absolute numerator sums below `2^19`.
Identity, basis-vector, sign, and power-of-two transformations are checked
only on bounded exact inputs. Tests also cover output ordering, independent
output ownership, per-output special values, structural validation before
allocation, and zero axes paired with `usize::MAX` without large allocations.

Regenerate and check the fixtures from the repository root with Python 3.7 or
newer; no Python packages are needed:

```sh
python3 scripts/generate-reference-fixtures.py
python3 scripts/generate-reference-fixtures.py --check
cargo test --locked --test numerical_support --no-default-features
```

CI checks that regeneration matches the committed fixture. New fixtures must
record their source inputs, generation procedure, reference precision, output
order, and any rounding performed during conversion. Required checks use fixed
fixtures; add a seeded generator only when a specific algorithm needs it and
retain a minimal failing case.

## LU and residual reference coverage

The [LU and residual verification specification](lu-verification.md) defines
exact-rational systems, analytical factors, candidate residuals, numerical
budgets, and API restrictions for the [LU contract](lu-solve.md). These
system references are consumed by `tests/lu_factorization.rs`, alongside
validation, ownership, pivot-state, and arithmetic-failure cases. LU unit tests
check packed storage, allocation order, and buffer reuse. Solve and residual
references prepare verification of their specified APIs; regenerating reference
data does not exercise those unimplemented operations. Add their public
behavior tests and intended failing cases with their implementations.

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
commands, and CI requirements. CI also verifies reference-fixture regeneration
and compiles and smoke-tests the benchmark targets.
