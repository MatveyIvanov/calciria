# Initialization and transpose

These methods require the `linalg` feature and operate on `Vector<f64>` and
`Matrix<f64>`. Construction from existing data and structural access remain
available for generic element types without this feature.

## Public API

| Method | Return type | Result |
| --- | --- | --- |
| `Vector::zeros(len)` | `Result<Vector<f64>, AllocationError>` | `len` positive zeros |
| `Matrix::zeros(rows, cols)` | `Result<Matrix<f64>, MatrixInitializationError>` | A matrix of positive zeros with the supplied shape |
| `Matrix::identity(size)` | `Result<Matrix<f64>, MatrixInitializationError>` | A square identity matrix of dimension `size` |
| `matrix.transpose()` | `Result<Matrix<f64>, AllocationError>` | A new owned matrix with exchanged dimensions |

Both error types are exposed through `calciria::error`.
`MatrixInitializationError` requires `linalg`; `AllocationError` is available
in every build under the [container contract](container-api.md#allocation-errors).

Enable `linalg` to use these methods:

```rust,ignore
use calciria::{Matrix, Vector};

let mut vector = Vector::zeros(3)?;
vector[1] = 5.0;

let zeros = Matrix::zeros(2, 3)?;
let identity = Matrix::identity(3)?;
let transposed = zeros.transpose()?;
assert_eq!((transposed.row_count(), transposed.column_count()), (3, 2));
assert_eq!(identity[(1, 1)], 1.0);
```

## Values and shapes

Zero initialization writes exactly `0.0`, including its positive sign.
Identity writes exactly `1.0` on the diagonal and positive zero elsewhere.
Neither operation needs a tolerance in its correctness checks.

Zero dimensions are valid. `Vector::zeros(0)` has length zero; `Matrix::identity(0)`
has shape `0 x 0`. A zero matrix retains both supplied dimensions, including
`0 x usize::MAX` and `usize::MAX x 0`.

Transpose borrows the source and produces a matrix with
`result[(col, row)] = source[(row, col)]`. It copies elements without arithmetic:
finite values and infinities retain their values, signed zeros retain their
sign, and NaNs remain NaNs. It accepts non-finite elements. Tests of NaN
placement use `is_nan()` rather than ordinary equality.

The result owns its storage, can outlive the source, and can be changed
independently. The source remains unchanged on success and error. Transposing
twice restores the original shape and element placement.

An empty transpose exchanges dimensions and completes in constant time without
allocating element storage, even if the nonzero dimension is `usize::MAX`.

## Errors and validation order

`MatrixInitializationError` is a non-exhaustive enum implementing `Debug`,
`Display`, and `std::error::Error`:

```rust,ignore
pub enum MatrixInitializationError {
    SizeOverflow { rows: usize, cols: usize },
    Allocation { source: AllocationError },
}
```

`Matrix::zeros` performs these checks in order:

1. Check that `rows * cols` fits in `usize`. Otherwise return `SizeOverflow`
   with the supplied dimensions.
2. Validate the output buffer layout under the
   [allocation contract](container-api.md#new-buffer-validation).
3. Reserve element storage fallibly and then initialize the reserved buffer.

`Matrix::identity(size)` uses the same checks with both dimensions equal to
`size`. Layout and reported reservation failures are wrapped in `Allocation`.
Its `Error::source()` exposes the `AllocationError`; a reservation failure in
turn exposes the underlying `TryReserveError`. A size overflow has no source.

`Vector::zeros` validates and reserves its output buffer without a separate
shape product. Transpose uses the already-validated source element count for
its result buffer. These methods return `AllocationError` directly because
allocation is their only expected failure domain.

As specified in [ADR 0011](adr/0011-fallible-buffer-allocation.md), failures
reported by reservation return through `Result`; process termination by an
allocator or operating system is outside that guarantee.

## Complexity and verification

Zero vector initialization uses O(n) time and element storage. Zero matrix
initialization and transpose use O(rows * cols); identity uses O(size squared).
Every empty result takes constant time and needs no element-storage allocation.

Initialization tests use analytical zero and identity values. Transpose tests
use the exact-rational rectangular [reference fixture](testing.md#reference-fixtures-and-numerical-helpers),
explicit coordinate mappings, and double-transpose properties. Values copied
from the finite fixture require zero tolerance.

[Benchmarks](benchmarking.md#workloads) include result allocation and compare
these operations with nalgebra on square and rectangular inputs.
