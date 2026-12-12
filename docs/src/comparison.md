# Approximate comparison

With `linalg`, `Matrix<f64>::approx_eq` and `Vector<f64>::approx_eq` compare
corresponding elements using a checked `ComparisonTolerance`. They borrow both
inputs, allocate no storage, and leave the inputs unchanged.

```rust
use calciria::{ComparisonTolerance, Vector};

let left = Vector::from_vec(vec![1.0, 2.0]);
let right = Vector::from_vec(vec![1.001, 2.002]);
let tolerance = ComparisonTolerance::new(0.0, 0.01)?;
assert!(left.approx_eq(&right, tolerance)?);
assert_ne!(left, right);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Tolerances

`ComparisonTolerance::new(absolute, relative)` validates both arguments and
returns `Result<ComparisonTolerance, ToleranceError>`. The type is `Copy` and
`Clone`; its private fields are exposed through `absolute()` and `relative()`
getters. Construct a new checked value to change tolerances.

| Argument | Valid values | Invalid argument |
| --- | --- | --- |
| Absolute | Finite and nonnegative | `ToleranceError::InvalidAbsolute { value }` |
| Relative | Finite, nonnegative, and less than one | `ToleranceError::InvalidRelative { value }` |

Absolute validation precedes relative validation. Either sign of zero is
accepted and preserved; the signs have identical comparison behavior.
There is no default tolerance. Select both values for the precision, scale,
and accuracy requirements of the problem. Absolute tolerance has the same
units as the compared values; relative tolerance is dimensionless.

## Scalar rule and floating-point evaluation

For finite real values, the intended symmetric rule is

\\[
|a-b| \leq \max\left(\mathrm{absolute},
\mathrm{relative}\,\max(|a|,|b|)\right).
\\]

The `f64` evaluation order is part of the contract:

1. If `a == b`, return true. This includes signed zeros and equal-sign infinities.
2. If either remaining operand is non-finite, return false. NaN is never close,
   including when comparing a container with itself.
3. Compute `difference = abs(a - b)` using rounded `f64` subtraction.
   If it overflows to infinity, return false.
4. If `difference <= absolute`, return true.
5. Compute `scale = max(abs(a), abs(b))`, which is positive at this stage.
   Return `difference / scale <= relative`, using rounded `f64` division.

No implicit epsilon is added. Both tolerances zero give ordinary scalar
`f64` equality. Comparisons at a rounding boundary follow the steps above;
they need not match exact real arithmetic or a multiplication-based evaluation
of the formula.

Normalization avoids rounding a tiny relative threshold up to the smallest
positive subnormal. For example, with `m = f64::from_bits(1)`, zero and `m`
are not close at absolute tolerance zero and relative tolerance `0.75`:
the normalized difference is one. Computing `0.75 * m` would instead round
up to `m`. An overflowing difference is safely rejected because the absolute
tolerance is finite and the relative tolerance is less than one.

Approximate equality is symmetric but not transitive. For example, with
absolute tolerance one and relative tolerance zero, zero is close to one,
and one is close to two, but zero is not close to two. It does not define an
equivalence relation for identity or hashing. Ordinary `f64` equality also
keeps its NaN exception: NaN is unequal to itself.

## Containers and errors

The signatures are:

```rust,ignore
fn approx_eq(&self, other: &Self, tolerance: ComparisonTolerance)
    -> Result<bool, MatrixComparisonError>;
fn approx_eq(&self, other: &Self, tolerance: ComparisonTolerance)
    -> Result<bool, VectorComparisonError>;
```

Matrix dimensions or vector lengths are checked before any elements.

| Situation | Result |
| --- | --- |
| Equal shape or length, every pair close | `Ok(true)` |
| Equal shape or length, at least one pair not close | `Ok(false)` |
| Different matrix dimensions | `MatrixComparisonError::ShapeMismatch { left_rows, left_cols, right_rows, right_cols }` |
| Different vector lengths | `VectorComparisonError::LengthMismatch { left_len, right_len }` |

Every element pair uses its own scale. A large value elsewhere in the
container cannot mask a mismatch near zero. Equal-shaped empty matrices and
empty vectors compare close; `0 x 3` and `3 x 0` produce a shape error.
Equal element counts do not establish equal matrix dimensions.

Comparison stops at the first pair that is not close. Worst-case time is
O(number of elements), with O(1) auxiliary space. Shape errors and empty
comparisons take constant time. No traversal order is exposed by this API.
Exact `PartialEq` behavior remains independent of these methods.

All three public error enums are available under `calciria::error`, implement
`Debug`, `Display`, and `std::error::Error`, and are `#[non_exhaustive]`.
Their variants carry the original arguments or dimensions and have no source
error. Error-message wording is not a compatibility guarantee.
