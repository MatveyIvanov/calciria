# Matrix products

The `linalg` feature provides checked products on `Matrix<f64>`:

| Method | Result | Accumulation |
| --- | --- | --- |
| `matmul(&self, other: &Self)` | `Result<Matrix<f64>, MatrixProductError>` | Default compensated |
| `matmul_using(&self, other: &Self, accumulation: DotAccumulation)` | `Result<Matrix<f64>, MatrixProductError>` | Explicit choice |
| `matvec(&self, other: &Vector<f64>)` | `Result<Vector<f64>, MatrixVectorProductError>` | Default compensated |
| `matvec_using(&self, other: &Vector<f64>, accumulation: DotAccumulation)` | `Result<Vector<f64>, MatrixVectorProductError>` | Explicit choice |

The error types are exported from `calciria::error`; `Matrix`, `Vector`, and
`DotAccumulation` are exported from the crate root. Each call borrows its
operands and returns a new owned result. Inputs remain unchanged on success
and failure. Results remain valid after inputs are changed or dropped.

```rust
use calciria::{DotAccumulation, Matrix, Vector};

let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
let c = a.matmul(&b)?;
assert_eq!(c, Matrix::from_vec(2, 2, vec![58.0, 64.0, 139.0, 154.0])?);

let x = Vector::from_vec(vec![1.0, -1.0, 2.0]);
assert_eq!(a.matvec(&x)?, Vector::from_vec(vec![5.0, 11.0]));
assert_eq!(a.matmul_using(&b, DotAccumulation::Uncompensated)?, c);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Shapes and mathematics

For an `m x k` matrix `A` and a `k x n` matrix `B`, `A.matmul(&B)` returns an
`m x n` matrix `C`, with zero-based logical coordinates

\\[ C_{ij} = \sum_{p=0}^{k-1} A_{ip} B_{pj}. \\]

For a vector `x` of length `k`, `A.matvec(&x)` returns a vector `y` of length
`m`, with

\\[ y_i = \sum_{p=0}^{k-1} A_{ip} x_p. \\]

Only the inner dimensions must agree; rectangular matrices are supported.
The order of operands matters. `matmul` is matrix multiplication; the
[element-wise arithmetic](arithmetic.md) methods have their own contracts.

## Empty dimensions

Empty matrices retain both dimensions. Compatibility is checked even if the
result would be empty.

| Inputs | Result |
| --- | --- |
| `(0 x k) * (k x n)` | Empty `0 x n` matrix |
| `(m x k) * (k x 0)` | Empty `m x 0` matrix |
| `(m x 0) * (0 x n)` | `m x n` matrix filled with positive zero |
| `(0 x k) * vector(k)` | Empty vector |
| `(m x 0) * vector(0)` | Vector of `m` positive zeros |

A zero inner dimension is an empty sum. The output count and allocation must
still be valid: two empty input matrices can request an unrepresentably large
nonempty result. A zero output count returns in constant time without visiting
any input elements, including when another dimension equals `usize::MAX`.

## Numerical behavior

Each output scalar follows the selected [dot-product contract](vector-reductions.md).
The short methods delegate to their `_using` counterpart with
`DotAccumulation::default()`, which selects `Compensated`.

`Compensated` evaluates separately rounded `f64` products in increasing inner
index order, then uses Neumaier accumulation. Non-finite products, a non-finite
main sum, or a non-finite correction permanently switch that scalar reduction
to ordinary accumulation from its current main sum, discarding the correction.
Other output elements have independent accumulation state.

`Uncompensated` uses ordinary, separately rounded products and additions without
a correction. Grouping is an implementation detail. It can lose small
contributions under cancellation. The choice changes accumulation behavior,
not dimensions, ownership, or structural error handling.

NaN propagates to any output whose reduction contains it. An infinite value
multiplied by zero produces NaN; products are not skipped merely because one
operand is zero. Opposing infinite contributions produce NaN. Infinite
contributions of one sign retain that infinity when no invalid arithmetic
occurs. NaN sign and payload are unspecified. Empty reductions return positive
zero. There is no input-wide scan rejecting non-finite values.

Overflow, underflow, and non-finite results are returned inside `Ok`.
Compensation does not repair product rounding or product underflow, and an
intermediate overflow can destroy a finite mathematical answer. Neither mode
guarantees universally correct rounding, small relative error under strong
cancellation, or bitwise equality with another library.

For `Uncompensated`, the dot-product absolute error bound applies independently
to each element: `gamma_k * sum(abs(exact_products))`, where
`gamma_k = ku / (1 - ku)`, `u = 2^-53`, and `ku < 1`. This rounding model
assumes no intermediate overflow or underflow; exact zero intermediates are
permitted. Fixtures include reference-rounding error in their bounds.

## Errors and validation

Both error enums implement `Debug`, `Display`, and `std::error::Error` and are
`#[non_exhaustive]`.

| Error | Fields | Meaning |
| --- | --- | --- |
| `MatrixProductError::ShapeMismatch` | `left_rows`, `left_cols`, `right_rows`, `right_cols` | Left columns differ from right rows |
| `MatrixProductError::SizeOverflow` | `rows`, `cols` | The output dimension product exceeds `usize::MAX` |
| `MatrixVectorProductError::ShapeMismatch` | `matrix_rows`, `matrix_cols`, `vector_len` | Matrix columns differ from vector length |
| Either error's `Allocation` | `source: AllocationError` | The output layout or fallible reservation failed |

The validation order is:

1. Check input compatibility, before visiting elements or allocating storage.
2. For `matmul`, check the output dimension product using checked arithmetic.
3. Validate the output buffer layout and reserve storage fallibly.
4. Evaluate the selected numerical kernel and return the completed result.

Structural variants have no source. Allocation variants expose their
`AllocationError` and preserve any underlying reservation failure. Diagnostic
wording is not a compatibility guarantee. The shared
[allocation contract](container-api.md#allocation-errors) describes the
per-buffer size limit and reservation guarantees.

## Work and storage

The current kernels traverse rows of the left matrix and columns of the right
matrix directly. They allocate the output buffer and do not pack or transpose
the inputs into temporary buffers. Matrix-vector multiplication reads each
matrix row and the borrowed vector. Execution is synchronous and single-threaded.

For a nonempty output, matrix multiplication takes O(m n (k + 1)) time and
O(m n) output storage; matrix-vector multiplication takes O(m (k + 1)) time and
O(m) output storage. The `+ 1` accounts for initializing output when `k` is zero.
Both use constant auxiliary space outside the result. A shape error, size
error, or successful empty output takes constant time.

Verification uses independently generated exact rational references, analytical
cases, justified per-output error budgets, and bounded mathematical properties.
See [testing](testing.md) and [benchmarking](benchmarking.md).
