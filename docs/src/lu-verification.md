# LU and solve verification

The [LU contract](lu-solve.md) is exercised by public integration tests, unit tests, executable rustdoc examples, and compile-fail checks. Factorization tests consume the independent system references below. Solve and residual APIs remain specified but unimplemented; their reference data prepare independent numerical evidence for those operations. Regeneration validates reference data and does not replace behavioral tests under the [testing policy](testing.md).

## Independent references

`scripts/linear_system_references.py`, called by `scripts/generate-reference-fixtures.py`, uses Python 3.7 or newer and only the standard library. The checked-in `tests/fixtures/linear_systems.rs` and `tests/fixtures/residual_checks.rs` require neither Python nor network access when consumed by Rust tests.

Inputs are finite binary64 values recorded by their original bits. Matrices and factors use row-major order; vectors use logical index order. `Fraction.from_float` recovers the exact stored inputs, including values such as the rounded binary64 approximation to `1/3`. Non-finite inputs, shape errors, allocation failures, and compile-time restrictions belong to separate contract tests rather than rational reference arithmetic.

For square systems of order at most three, the reference computes determinants by the Leibniz permutation formula and solutions by Cramer's rule. It then verifies every equation with exact rational products and sums. It does not run floating-point Gaussian elimination or triangular substitution. The supplied lower and upper factors are analytical constructions; exact multiplication verifies `P * A = L * U`. Every supplied factor is exactly representable. Permutation expectations follow the uniquely largest pivot magnitudes or the explicit first-tie rule of the small constructed examples.

The infinity-norm condition number is independently computed as `||A||_inf * ||A^-1||_inf`, using Cramer's rule on each identity column for the inverse. Singular cases store `infinite`; the empty case stores zero by fixture convention. This reference condition number is evidence about the example, not a proposed library diagnostic.

Residual references compute every product, residual, positive denominator, row ratio, and maximum with exact `Fraction` arithmetic on the original bits. In particular, they never call the specified floating-point diagnostic sequence. Rational strings preserve these mathematical values even when a denominator exceeds binary64's range or a nonzero ratio rounds to zero. A final conversion proposes the nearest binary64 value and is certified against exact neighboring midpoints, including significand parity for ties to even. Conversion errors and numerical budgets are rounded upward. Factor entries need no conversion budget because they are exact.

Regenerate and check the data from the repository root:

```sh
python3 scripts/generate-reference-fixtures.py
python3 scripts/generate-reference-fixtures.py --check
```

The check regenerates both files alongside the existing reference fixtures. Changing a budget requires a numerical justification; it must not be adjusted merely to admit a failing implementation.

## Solve measures and budgets

Let `u = 2^-53`, `x*` be the exact rational solution of the stored system, `x_ref` its once-rounded reference, and `x_hat` the solution under test. Use three distinct measures:

| Measure | Definition | Interpretation |
| --- | --- | --- |
| Reconstruction | `rho = ||P*A - L*U||_inf / ||A||_inf` | Accuracy of the extracted factors with the documented permutation |
| Forward error | `f = ||x_hat - x_ref||_inf / ||x_ref||_inf` | Distance to the independent solution reference, with conversion error budgeted |
| Componentwise backward error | `eta = max_i abs(b_i - sum_j a_ij*x_hat_j) / (abs(b_i) + sum_j abs(a_ij*x_hat_j))` | Satisfaction of the original equations, each at its own scale |

For an empty system all three measures are zero. A zero denominator in reconstruction or forward error is handled by checking absolute zero error; it never justifies a nonzero numerator. True zero-over-zero residual rows contribute zero. Reconstruction and backward-error calculations used as mathematical oracles must employ exact rational arithmetic or an independently justified evaluation budget. Calling the production matrix product, comparison API, or residual checker does not supply an independent oracle. Future Rust tests may use analytical identities for these short cases or additional exact precomputed candidate references.

| Fixture class | Factor and solution expectations | Numerical budget |
| --- | --- | --- |
| `empty` | Empty factors, permutation, and solution | Zero |
| `two_unique_row_swaps` | `p = [2,0,1]`, `x = [1,2,-1]`; unit lower entries include `1/4` and `1/2` | `rho = f = eta = 0` |
| `first_maximum_tie` | Keep current row zero when pivot magnitudes tie; `x = [1,1]` | `rho = f = eta = 0` |
| `sensitive_dyadic` | `A = [[1,1],[1,1+delta]]`, `delta = 2^-40`, `b = [2,2+delta]`, `x = [1,1]` | `rho = f = eta = 0` for this exactly representable solve |
| `well_conditioned`, `small_normal_scale`, `large_normal_scale` | `A = s*[[4,1],[1,3]]`, `b = s*[1,2]`, `s` in `1, 2^-500, 2^500`; `x* = [1/11,7/11]` | `rho = 0`, `f <= 4u`, mathematical `eta <= 4u` |
| `exact_singular`, `zero_column_skip` | Exact singular factors, with first zero pivots at indices one and zero respectively | Exact factor reconstruction; classify strict construction and conversion failures instead of comparing a solution |
| `rounded_zero_pivot` | Exact input is nonsingular, but the specified floating-point update gives a zero second pivot | Classify strict construction failure; no factor-comparison or solve budget applies |

All operations in the zero-budget cases are exact dyadic products, sums, and divisions at the selected sizes. In the two-swap case the first maximum is four rather than one or zero, and the second maximum is two rather than one. The second row exchange must move the already-stored lower multipliers as well as the active rows. The permutation `[2,0,1]` is not its own inverse, which distinguishes `P*A` from the opposite convention.

The well-conditioned matrix has exact `L = [[1,0],[1/4,1]]` and `U = [[4,1],[0,11/4]]`, scaled in `U` by `s`, and condition number `25/11`. Forward substitution gives exactly `[s,7s/4]`. The only inexact essential division gives `x_hat[1] = RN(7/11)`; subtraction in `x_hat[0] = (1-x_hat[1])/4` is exact by the binary64 subtraction property for operands within a factor of two, and division by four is exact. Power-of-two scaling stays normal and preserves this argument in the chosen range. Thus the solution error relative to `x*` is at most `u`, and comparison to `x_ref`, including its own rounding and the measured ratio, fits within `4u`. The first equation's mathematical residual is zero. The second is bounded by `(7s/4)*u`, while its denominator is at least `2s`, giving `eta <= 7u/8`; `4u` conservatively includes evaluation allowance for a separately justified finite test metric. The fixture stores each coordinate's upward-rounded reference conversion error explicitly.

The sensitive matrix has condition number `(2+delta)^2/delta`, approximately `2^42`. Its selected solve is exact despite poor conditioning. The independent residual fixture `sensitive_forward_error` uses the candidate `[0,2]`: its forward error is one, while its mathematical backward error is only `delta/(4+3delta)`. These are separate assertions. A small computed residual cannot be promoted to a uniform forward-error guarantee.

For `rounded_zero_pivot`, let `q = RN(1/3)`. The determinant of `[[3,1],[1,q]]` is exactly `-2^-54`. The first multiplier rounds to `q`, so the separately rounded trailing update is exactly `q-q = 0`. Its exact solution and nonzero determinant are emitted for interpretation; strict construction must still report the computed zero pivot. General construction retains the computed zero, and conversion to the strict state must return the original general factorization. No mathematical singularity claim follows from this failure.

## Residual diagnostic classes

The checker computes a diagnostic from separately rounded products, row normalization, and direct Neumaier accumulation of `[b_scaled, -p_scaled[0], ...]`. Its acceptance decision compares that diagnostic with a validated tolerance; it is not an exact residual certificate. The fixture enum separates comparisons to the mathematical reference from deliberately different results and numerical failures.

| Class | Assertion against the independent reference | Budget rationale |
| --- | --- | --- |
| `Exact` | Require the specified zero or one exactly | All relevant normalized terms and sums are exact dyadics, or the row contains only a single nonzero contribution |
| `Bounded`, ordinary selected cases | Absolute difference from `eta_rounded` at most the emitted upward-rounded limit | `64*(n+1)*u` plus exact reference conversion error, restricted to these short normal-arithmetic examples |
| `Bounded`, `direct_residual_cancellation` | Absolute difference from `eta_rounded` at most `4u*eta_exact` plus reference conversion error | A relative-scale budget prevents an erroneous zero residual from passing |
| `RoundedProducts` | Require computed zero while retaining the strictly positive mathematical reference | Intentional separately rounded product information loss; do not compare this result with a small mathematical-error budget |
| Product, scaling, and ratio range failures | Check error classification, stage, coordinates, progress, and candidate preservation | No success-value tolerance applies |

For the ordinary bounded examples, there are at most three normalized terms including the right-hand side. Every product and nonzero normalized term is normal and finite, the largest normalized magnitude is one, and the exact positive normalized denominator is at least one. Product and normalization rounding each introduce at most a unit-roundoff relative error. A conservative accounting reserves eight rounding units per accumulated term for the direct sum, correction expressions, correction addition, and finish, then allows perturbations of both numerator and denominator and the final division. The `64*(n+1)*u` absolute budget exceeds this short-case allowance, including reference conversion separately. It is intentionally an absolute diagnostic budget: cancellation can make a relative bound unsuitable. It is not a theorem for arbitrary row lengths, subnormals, extreme mixed scales, or arbitrary conditioning.

The sharper cancellation example has row `[B,1]`, `B = 1e16`, candidate `[1,1]`, and right-hand side `B`. Its exact residual is `-1`, and its exact ratio is `1/(2B+1)`. A rounded dot product followed by subtraction can produce zero. Direct normalized accumulation retains the small term `q = RN(1/B)` after cancelling the two units. The corrected numerator has magnitude `q`, and the positive denominator rounds to two. The computed ratio is `q/2`; rounding `q` and replacing `2+1/B` by two fit within the chosen `4u` relative allowance. The generated bound is much smaller than the nonzero reference, so zero fails.

The intentional product-rounding case uses products `(1+2^-52)*(1-2^-52)` and `1*(-1)`, with right-hand side zero. Their exact sum is `-2^-104`, but separately rounded products are one and minus one. The mathematical ratio is `2^-104/(2-2^-104)` and the computed diagnostic is zero. This finite, normal case demonstrates a limitation that compensation and range guards do not detect.

## Residual examples and failure stages

| Fixture | Mathematical reference or specified failure |
| --- | --- |
| `row_scale_masking` | `diag(1000,1)`, candidate `[1,0]`, right-hand side `[1000,1]`: `eta = 1`; the first row's larger scale cannot hide the second row |
| `rectangular` | A `2 x 3` matrix with a compatible length-three candidate; maximum ratio one |
| `empty`, `zero_rows` | `0 x 0` and `0 x 2`: zero maximum, no worst row, after all finite-input checks |
| `zero_columns_nonzero_rhs` | `2 x 0` with right-hand side `[0,2]`: maximum one, rejected for every valid tolerance |
| `zero_columns_zero_rhs`, `zero_row` | True zero denominator: zero row contribution |
| `denominator_exceeds_binary64` | `t = 2^1022`, row `[3t]`, candidate `[1]`, right-hand side `2t`: denominator `5t`, ratio `1/5`; normalized evaluation succeeds |
| `product_underflow` | `min_subnormal * 1/2` is mathematically nonzero but rounds to zero: `Product`, column zero |
| `normalization_underflow` | Finite products `[min_subnormal, max_finite]`: the first scales to zero: `ProductScaling`, column zero |
| `rhs_normalization_underflow` | Right-hand side `min_subnormal` normalized by `max_finite`: `RightHandSideScaling`, no column |
| `ratio_underflow` | Row `[-min_subnormal,1]`, candidate `[1,1]`, right-hand side one: a nonzero normalized numerator divided by the rounded denominator two becomes zero: `Ratio`, no column |
| `product_overflow` | `max_finite * 2`: `Product`, column zero, non-finite arithmetic error |

These single-row range failures have zero completed rows. Later-row failures need additional behavioral tests to establish progress semantics. `eta_reference_error` is an upward-rounded bound on conversion error; when the true error is below the smallest positive binary64 number, this bound can itself be one minimum subnormal. That bound describes the stored mathematical reference and never converts a failure-class fixture into an accepted diagnostic.

## Required behavioral and type checks

The following cases supplement the numerical fixtures. Implemented LU construction, extraction, and state conversion have behavioral and type checks; solve and residual checks apply when those APIs are implemented. All checks follow the [testing](testing.md), [allocation](container-api.md#allocation), and [benchmarking](benchmarking.md) rules.

| Area | Required checks |
| --- | --- |
| Factor ownership and reconstruction | Source preservation on every path; factors survive source mutation and destruction; extracted matrices are independent; permutation is a bijection in the stated convention; unit lower diagonal and structural positive zeros; two successive swaps include prior multipliers |
| Pivot states | Strict zero rejection and first index; either sign of zero; general zero-column skipping and later elimination; tiny nonzero pivots without an arbitrary cutoff; successful consuming conversion without refactorization; failed conversion returns unchanged factors; both empty states |
| Solve behavior | Independent solution and reconstruction comparisons; repeated right-hand sides; default versus explicit raw policy; one-shot versus reused factors; empty solution; direct compensated cancellation in both triangular passes; permitted finite underflow; division, product, accumulation, correction, and finish non-finite failures |
| Residual validity | Rectangular and zero-axis cases; matrix, right-hand side, and candidate finite scans in the specified order; all candidate elements checked even for zero rows; NaN and both infinities rejected; signed zeros accepted; candidate unchanged on success and all errors |
| Tolerance and reports | Both zero signs normalize to positive zero; finite `[0,1)` bounds; negative, one, NaN, and infinities rejected; inclusive boundary acceptance; all rows evaluated; global maximum and first tied row; complete report on tolerance failure; completed-prefix progress on later arithmetic failure |
| Checked solve recovery | Checked LU uses the supplied original system, not reconstructed factors; its reference matrix must be square with the LU dimension; no candidate after solve failure; a complete candidate survives residual rejection and numerical checking failure; wrapper is read-only and consuming extraction discards the wrapper |
| Validation and allocation | Shape before finite scans, finite scans before layouts, all known layouts before reservations; typed sources and buffer order; layout-only huge-size tests and controlled reservation failure, never real OOM; input preservation; residual checking and state conversion allocate no new buffers |
| Feature and type boundaries | Numerical APIs only with `linalg`; `Lu<AnyPivots>` has no solve method; checked LU requires `CheckResidualAgainst`; unsupported policy/solver combinations fail; external `SolveMode` implementations fail; invariant-bearing fields cannot be constructed or mutated; borrowed reference policy cannot outlive its matrix |

Public compile-fail examples must isolate each intended restriction and include compiling counterparts. Inspect the intended compiler diagnostics on the MSRV and development compiler; an unrelated missing import or nonexistent API before implementation is not valid evidence. Do not add failing doctests solely to represent this specification.

Metamorphic checks use bounded exact dyadic systems or the explicitly budgeted normal-scale examples. Permuting equations must preserve the mathematical solution, with the permutation convention checked separately. Uniform nonzero power-of-two scaling of `A` and `b` preserves the mathematical solution and residual measure while all relevant quantities remain in the documented bounded domain. Compare computed results with the case's justified budget; do not promise global bitwise invariance across underflow, overflow, arbitrary scaling, algorithms, or targets.

Factorization benchmarks check analytical factors and reconstruction outside timing; see the [LU workloads](benchmarking.md#lu-factorization). Measure factorization, complete one-shot solving, reused solving, independent checking, and checked solving as distinct workloads, including each public call's allocations. Prepare factors outside timing only for the reuse workload. Check independent accuracy, failure classification, and input preservation outside timing, and align accuracy and allocation scope before comparing another implementation. Reference data alone introduce no timing threshold or performance claim.
