# Dot product and Euclidean norm

The `linalg` feature provides scalar reductions on `Vector<f64>` with default
methods and explicit algorithm selection:

| Method | Result | Meaning |
| --- | --- | --- |
| `dot(&self, other: &Self)` | `Result<f64, VectorDotProductError>` | Dot product with compensation |
| `norm_l2(&self)` | `f64` | Euclidean length with scaling |
| `dot_using(&self, other: &Self, accumulation: DotAccumulation)` | `Result<f64, VectorDotProductError>` | Dot product using the selected accumulation |
| `norm_l2_using(&self, algorithm: NormAlgorithm)` | `f64` | Euclidean length using the selected algorithm |

All methods borrow and preserve their inputs, take O(n) time in the worst case and
O(1) additional space, and allocate no storage. Other element types retain
their structural container API without these numerical methods.

```rust
use calciria::Vector;

let left = Vector::from_vec(vec![3.0, 4.0]);
let right = Vector::from_vec(vec![2.0, -1.0]);
assert_eq!(left.dot(&right)?, 2.0);
assert_eq!(left.norm_l2(), 5.0);
# Ok::<(), calciria::error::VectorDotProductError>(())
```

## Algorithm selection

`DotAccumulation` and `NormAlgorithm` are exported from the crate root with
`linalg`. They are non-exhaustive enums implementing `Copy`, `Clone`, `Debug`,
`PartialEq`, `Eq`, and `Default`.

| Choice | Behavior |
| --- | --- |
| `DotAccumulation::Compensated` (default) | Neumaier summation of separately rounded products |
| `DotAccumulation::Uncompensated` | Ordinary products and accumulation without a correction |
| `NormAlgorithm::Scaled` (default) | Running-scale sum of squares |
| `NormAlgorithm::Unscaled` | Direct squares, uncompensated accumulation, then square root |

`dot` delegates to `dot_using` with `DotAccumulation::default()`; `norm_l2`
delegates to `norm_l2_using` with `NormAlgorithm::default()`. Defaults preserve
the compensated and scaled contracts below. The explicit methods dispatch
once before the numerical loop. Algorithm choice neither changes the vector
nor affects subsequent calls or other consumers.

```rust
use calciria::{DotAccumulation, NormAlgorithm, Vector};

let left = Vector::from_vec(vec![3.0, 4.0]);
let right = Vector::from_vec(vec![2.0, -1.0]);
assert_eq!(left.dot_using(&right, DotAccumulation::Uncompensated)?, 2.0);
assert_eq!(left.norm_l2_using(NormAlgorithm::Unscaled), 5.0);
# Ok::<(), calciria::error::VectorDotProductError>(())
```

Compensation reduces summation error; scaling protects the range of
intermediate squares. They are distinct numerical properties. The choice
enums therefore have separate types. Selecting an alternative does not promise
a particular speedup or a bitwise match with another implementation.

## Dimensions and empty inputs

`dot` and `dot_using` require equal lengths. The check precedes examining any elements,
including NaNs and infinities. `VectorDotProductError::LengthMismatch` carries
`left_len` for the receiver and `right_len` for the other operand. The error
implements `Debug`, `Display`, and `std::error::Error`, has no source error,
and is non-exhaustive. Message wording is not a compatibility guarantee.

The dot product of two empty vectors and the norm of an empty vector return
positive zero. An empty vector and a nonempty vector have incompatible lengths.
The norm of a vector containing only signed zeros also returns positive zero.

## Compensated dot-product accumulation

The mathematical operation is \\(a \cdot b = \sum_{i=0}^{n-1} a_i b_i\\).
For `Compensated`, each product is first computed with ordinary `f64` multiplication. The rounded
products are then accumulated in logical index order using Neumaier
compensation: a main sum and a separate correction retain contributions lost
when adding values of different magnitudes. The result adds the correction to
the main sum with ordinary `f64` arithmetic.

For `[1e16, 1, -1e16]` dotted with `[1, 1, 1]`, compensation returns `1`.
Ordinary sequential accumulation loses the unit contribution and returns `0`.
Compensation does not recover information already lost by multiplication.
For example, the exact product `(1 + 2^-52) * (1 - 2^-52)` is `1 - 2^-104`,
but its `f64` result is `1`. Subtracting `1` through the other dot-product
term gives `0`, even though the exact dot product is `-2^-104`.

If a product, the main sum, or the correction becomes non-finite, compensation
is permanently disabled for that call. The correction is discarded and the
current main sum continues with ordinary `f64` additions. This prevents the
compensation formula itself from turning a single infinite contribution into
NaN. The final addition of a finite main sum and finite correction can also
overflow.

Overflow is a numerical result, not a `VectorDotProductError`. Intermediate
overflow can destroy a representable mathematical answer: the dot product
of `[1e308, 1e308, -1e308]` and `[1, 1, 1]` returns positive infinity even
though the exact answer is `1e308`. Multiplication underflow and rounded-away
products are also not repaired.

The finite accumulation follows Neumaier's compensated summation, discussed
in [Ogita, Rump, and Oishi, Accurate Sum and Dot Product, section 1.1](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf).
Compensating the sum of rounded products does not provide the stronger
guarantees of compensating both products and additions.

## Uncompensated dot-product accumulation

`Uncompensated` evaluates ordinary `f64` products and sums without a correction
term. Independent accumulators allow work on several components at once; this
is synchronous execution, not internal threading. The current kernel uses eight
accumulators, combines them, and includes the remaining elements. Exact grouping
is an implementation detail: callers must not depend on sequential accumulation
order or equality with the compensated result.

Rounding can lose small contributions and strong cancellation can produce a
large relative error. Product or accumulation overflow and underflow remain
possible, including loss of a finite mathematical result. Non-finite results
are returned through `Ok`, with no numerical error variant.

For round-to-nearest arithmetic without intermediate overflow or underflow,
the absolute forward error is bounded conservatively by
\\[ |\widehat{a \cdot b} - a \cdot b| \le \gamma_n \sum_i |a_i b_i|,
\qquad \gamma_n = \frac{nu}{1-nu}, \qquad u=2^{-53}, \quad nu<1. \\]
Here `n` is the vector length, exact products and the sum on the right are real
arithmetic on the stored inputs, and exact zero intermediates are permitted.
The kernel's product-and-addition path for each term has at most `n` rounding
steps. The estimate does not give a small relative error when the exact dot
product is small compared with the sum of absolute products. Subnormal and
non-finite cases are checked separately from this relative rounding model.

## Euclidean-norm scaling

The mathematical operation is \\(\|x\|_2 = \sqrt{\sum_i x_i^2}\\).
`Scaled` maintains a scale and a sum of normalized squares while
visiting the elements once. A larger magnitude updates the scale and rescales
the accumulated sum. The result is `scale * sumsq.sqrt()`, using the standard
`f64` square root. The nonnegative norm is unchanged by flipping component
signs.

This avoids directly squaring the original magnitudes. For `[1e308, 1e308]`,
the norm is about `1.4142e308`, even though directly squaring either element
would overflow. For `[1e-300, 1e-300]`, it is about `1.4142e-300`, even though
the unscaled squares round to zero. A norm beyond the result range can still
produce infinity, as for `[f64::MAX, f64::MAX]`.

This is the classical running-scale approach in
[LAPACK DLASSQ 3.1.1](https://netlib.org/lapack/lapack-3.1.1/html/dlassq.f.html).
Divisions, normalized squares, accumulation, and the final multiplication
still round. Ratios of very different magnitudes can underflow, and very
small contributions can be lost. Scaling protects the intermediate range;
it does not guarantee a correctly rounded norm for every input.

## Unscaled Euclidean norm

`Unscaled` computes each `x_i * x_i`, sums the rounded squares using the
uncompensated kernel, and calls the standard `f64::sqrt`. It allocates no
storage. The mathematical formula is the same, but its intermediate range
is narrower than the scaled algorithm's.

For `[1e308, 1e308]`, unscaled squares overflow and the result is positive
infinity. For `[1e-300, 1e-300]`, the squares round to zero and the result is
positive zero. Both mathematical norms are representable. Even a single
`f64::MAX` element therefore has an infinite unscaled norm; the scaled norm
is exactly `f64::MAX`. Callers choosing this algorithm must account for the
magnitudes of squared inputs and their sum, not just the final norm.

## Exceptional values

| Input or operation | Result |
| --- | --- |
| A NaN in either dot-product operand, with matching lengths | NaN |
| Infinite element multiplied by zero in `dot` | NaN |
| Infinite contributions of opposite signs in `dot` | NaN |
| Infinite contributions of one sign without invalid arithmetic | That infinity |
| A NaN anywhere in `norm_l2`, including alongside infinity | NaN |
| Any signed infinity in `norm_l2`, without NaN | Positive infinity |

These special-value rules apply to both strategies of each operation. Norm
NaNs take precedence regardless of position. The scaled norm handles infinity
explicitly so that multiple infinite components do not introduce `inf / inf`;
the unscaled norm propagates special values through squares and their sum.
NaN signs and payloads are unspecified. These policies apply to scalar
results; no finite-result guarantee follows from `Ok` in `dot`.

## Accuracy and verification

Accuracy is assessed against the mathematical operation on the stored
binary64 inputs. Compensation reduces summation error when its intermediate
values remain finite, but multiplication error remains. Strong cancellation
can make the relative error of a dot product arbitrarily large. A finite
output alone does not establish accuracy. No strategy promises universally
correct rounding or general bitwise reproducibility across builds and targets.

Reference fixtures use exact rational dot products and exact rational sums
of squares. A high-precision square root supplies a candidate norm; exact
rational comparisons with squared binary64 rounding midpoints certify the
rounded reference independently of the production scaling algorithm.

Exact analytical cases require zero error. Short dot products with inexact
products use an absolute bound scaled by the sum of absolute exact products;
cancellation and product-rounding-loss cases have separate exact expectations.
Short finite normal-result norm cases use a length-dependent relative budget
that accounts for scaling arithmetic, square root, final multiplication, and
the error metric. Subnormal norms use an absolute budget in minimum-subnormal
units and require a nonzero result when specified. These fixture-specific
budgets do not promise a universal error bound for arbitrary inputs.

Uncompensated reference checks use their own absolute error budgets, including
the rounding of the independent reference. Bounded exact-dyadic inputs cover
all accumulator and tail lengths. Unscaled norms have independent certified
references in their finite ordinary domain, and explicit tests for the loss
of a representable norm through intermediate overflow or underflow.

The [testing policy](testing.md) specifies reference generation, error measures,
edge cases, and bounded numerical properties. The [benchmarking guide](benchmarking.md)
separates speed comparisons on shared accuracy domains from workloads with
different numerical behavior.
