# Dot product and Euclidean norm

The `linalg` feature provides two scalar reductions on `Vector<f64>`:

| Method | Result | Meaning |
| --- | --- | --- |
| `dot(&self, other: &Self)` | `Result<f64, VectorDotProductError>` | Sum of products of corresponding elements |
| `norm_l2(&self)` | `f64` | Euclidean length of the vector |

Both borrow and preserve their inputs, take O(n) time in the worst case and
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

## Dimensions and empty inputs

`dot` requires equal lengths. It checks lengths before examining any elements,
including NaNs and infinities. `VectorDotProductError::LengthMismatch` carries
`left_len` for the receiver and `right_len` for the other operand. The error
implements `Debug`, `Display`, and `std::error::Error`, has no source error,
and is non-exhaustive. Message wording is not a compatibility guarantee.

The dot product of two empty vectors and the norm of an empty vector return
positive zero. An empty vector and a nonempty vector have incompatible lengths.
The norm of a vector containing only signed zeros also returns positive zero.

## Dot-product accumulation

The mathematical operation is \\(a \cdot b = \sum_{i=0}^{n-1} a_i b_i\\).
Each product is first computed with ordinary `f64` multiplication. The rounded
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

## Euclidean-norm scaling

The mathematical operation is \\(\|x\|_2 = \sqrt{\sum_i x_i^2}\\).
The implementation maintains a scale and a sum of normalized squares while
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

## Exceptional values

| Input or operation | Result |
| --- | --- |
| A NaN in either dot-product operand, with matching lengths | NaN |
| Infinite element multiplied by zero in `dot` | NaN |
| Infinite contributions of opposite signs in `dot` | NaN |
| Infinite contributions of one sign without invalid arithmetic | That infinity |
| A NaN anywhere in `norm_l2`, including alongside infinity | NaN |
| Any signed infinity in `norm_l2`, without NaN | Positive infinity |

Norm NaNs take precedence regardless of position. Infinity is handled
explicitly so that multiple infinite components do not introduce `inf / inf`.
NaN signs and payloads are unspecified. These policies apply to scalar
results; no finite-result guarantee follows from `Ok` in `dot`.

## Accuracy and verification

Accuracy is assessed against the mathematical operation on the stored
binary64 inputs. Compensation reduces summation error when its intermediate
values remain finite, but multiplication error remains. Strong cancellation
can make the relative error of a dot product arbitrarily large. A finite
output alone does not establish accuracy. Neither method promises universally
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

The [testing policy](testing.md) specifies reference generation, error measures,
edge cases, and bounded numerical properties. The [benchmarking guide](benchmarking.md)
separates speed comparisons on shared accuracy domains from workloads with
different numerical behavior.
