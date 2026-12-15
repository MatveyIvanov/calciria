# Element-wise arithmetic

The `linalg` feature provides `add`, `sub`, and `scale` on `Matrix<f64>` and
`Vector<f64>`. Each method borrows its inputs and returns a new owned result
with the same dimensions or length. Inputs remain unchanged on success and
error; the result can outlive them and be changed independently.

```rust
use calciria::Vector;

let left = Vector::from_vec(vec![1.0, 2.0]);
let right = Vector::from_vec(vec![3.0, 4.0]);
let sum = left.add(&right)?;
let difference = left.sub(&right)?;
let scaled = left.scale(2.0)?;
assert_eq!(sum, Vector::from_vec(vec![4.0, 6.0]));
assert_eq!(difference, Vector::from_vec(vec![-2.0, -2.0]));
assert_eq!(scaled, Vector::from_vec(vec![2.0, 4.0]));
assert_eq!(left, Vector::from_vec(vec![1.0, 2.0]));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Shapes and ownership

Addition and subtraction require exactly equal matrix dimensions or vector
lengths. Matching element counts alone do not make matrix shapes compatible.
The shape check precedes result allocation and element arithmetic. Scaling
accepts any `f64` scalar and preserves the receiver's dimensions or length.

Empty vectors and equal-shaped empty matrices produce empty results. Both
matrix dimensions are retained, including `0 x usize::MAX` and
`usize::MAX x 0`. Comparing `0 x 3` with `3 x 0` for addition or subtraction
produces a shape error.

All operations use named methods and return `Result`; arithmetic operator
traits are not provided. `scale` multiplies each element by a scalar. It does
not denote a matrix product or a matrix-vector product.

## Numerical behavior

Each output element uses one ordinary Rust `f64` operation on the corresponding
inputs: `left + right`, `left - right`, or `element * scalar`. There is no
accumulation across elements. Finite, infinite, and NaN inputs are permitted,
including non-finite scalars in `scale`.

Overflow may return `Ok` containing infinity, underflow may produce a
subnormal or signed zero, and invalid arithmetic may produce NaN. Examples
include `infinity + -infinity`, `infinity - infinity`, and `infinity * 0.0`.
Scaling by zero therefore does not generally produce a zero container.
Signed-zero behavior follows the scalar operation; NaN output sign and
payload are not specified. See the [numerical contracts](numerics.md) and
[Rust's floating-point semantics](https://doc.rust-lang.org/std/primitive.f64.html).

Numerical results use the precision of `f64`. Exact-rational reference tests
round their expected finite results once to binary64. Special-value tests
check the specified classification and sign where applicable. These checks
are independent of the library's approximate-comparison implementation.

## Errors and allocation

| Method | Matrix error type | Vector error type |
| --- | --- | --- |
| `add`, `sub` | `MatrixArithmeticError` | `VectorArithmeticError` |
| `scale` | `AllocationError` | `AllocationError` |

`MatrixArithmeticError::ShapeMismatch` carries `left_rows`, `left_cols`,
`right_rows`, and `right_cols`. `VectorArithmeticError::LengthMismatch`
carries `left_len` and `right_len`. Left refers to the receiver; right refers
to the other operand.

Both arithmetic error enums also provide `Allocation { source }`, wrapping
an `AllocationError`. The wrapper exposes the allocation error through
`std::error::Error::source`; any underlying reservation failure retains its
source chain. All public error enums are non-exhaustive. Their structured
fields are part of the API; message wording is not a compatibility guarantee.

Output storage follows the [fallible allocation contract](container-api.md#allocation-errors).
There is no intermediate element buffer or copy of either input. A successful
nonempty operation takes O(number of elements) time and new element storage.
Empty results need no element-storage allocation and take constant time.
Shape errors are reported in constant time before attempting allocation.
