# Container API contract (v0.1)

This specification defines the v0.1 container API: construction, dimensions,
element access, exact equality, and errors. The v0.1 base API includes these
operations without `linalg`. The contract applies the shared ownership and error policies
in [ADR 0002](adr/0002-generic-containers.md) and
[ADR 0003](adr/0003-operations-and-errors.md).

## Public paths

The crate root exposes `Matrix<T = f64>` and `Vector<T = f64>`. The public
`error` module exposes the four error types:

```rust,ignore
use calciria::{Matrix, Vector};
use calciria::error::{
    AllocationError,
    MatrixAccessError,
    MatrixConstructionError,
    VectorAccessError,
};
```

In v0.1, the base API includes these types and structural operations without
`linalg`. Implementation modules remain private; the public paths do
not expose the source-file organization. Numerical methods and algorithms
follow the existing `linalg` feature boundary. The
[initialization and transpose contract](initialization.md) specifies their
methods and the feature-gated `MatrixInitializationError`.

## Construction from a vector

Both containers use the constructor name `from_vec`. The input is an owned
`Vec<T>`; neither constructor requires `T: Copy`, `T: Clone`, or numeric
capabilities. The input vector's ownership is transferred into the call.

| Constructor | Arguments | Outcome |
| --- | --- | --- |
| `Vector::from_vec` | `data: Vec<T>` | A `Vector<T>` whose length is `data.len()` |
| `Matrix::from_vec` | `rows: usize`, `cols: usize`, `data: Vec<T>` | `Result<Matrix<T>, MatrixConstructionError>` |

Vector construction has no separate dimension to validate and returns the
container directly. Matrix construction checks that the dimension product is
representable and equals the number of input elements. Invalid input returns
an error describing the structural failure.

### Matrix input order

Matrix data is supplied one complete row at a time, from left to right and
then from top to bottom. For a `2 x 3` matrix, the input sequence
`[1, 2, 3, 4, 5, 6]` describes:

```text
1 2 3
4 5 6
```

For example:

```rust,ignore
let vector = Vector::from_vec(vec![1.0, 2.0, 3.0]);

let matrix = Matrix::from_vec(
    2,
    3,
    vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
    ],
)?;
```

The input order is a public contract. Internal storage remains private under
[ADR 0002](adr/0002-generic-containers.md).

### Shape validation

`Matrix::from_vec` validates its arguments in this order:

1. Compute `rows.checked_mul(cols)`. If the element count does not fit in
   `usize`, return `MatrixConstructionError::SizeOverflow { rows, cols }`.
2. Compare the computed count with `data.len()`. On a mismatch, return
   `MatrixConstructionError::ElementCountMismatch` containing both dimensions
   and the expected and actual element counts.
3. Construct the matrix with the original dimensions and elements.

The input must contain exactly the required number of elements. Both too few
and too many elements are errors. An overflowing dimension product takes
precedence over a length mismatch.

Validation uses the number of initialized elements, `data.len()`. Spare vector
capacity does not change the matrix shape or make a shorter input valid. Once
the lengths agree, the existing `Vec<T>` already provides valid storage for
those elements; construction does not request another allocation or impose a
separate byte-capacity limit on it.

Zero dimensions preserve the supplied shape. A zero product is valid exactly
when the input is empty, including `(0, usize::MAX)` and `(usize::MAX, 0)`.
The checked product and length rules also apply to zero-sized element types.

| Dimensions | Input | Result |
| --- | --- | --- |
| `2 x 3` | Six elements | Success |
| `2 x 3` | Four elements | Length mismatch: expected 6, actual 4 |
| `2 x 3` | Seven elements | Length mismatch: expected 6, actual 7 |
| `0 x 3` | Empty | Success, preserving `0 x 3` |
| `3 x 0` | One element | Length mismatch: expected 0, actual 1 |
| `usize::MAX x 2` | Empty | Dimension-product overflow |
| `usize::MAX x 1` | Empty | Length mismatch: expected `usize::MAX`, actual 0 |

### Ownership on failure

A successful call gives the resulting container ownership of the elements.
When matrix construction returns an error, the input vector is dropped with
its elements. The error carries diagnostic information rather than the input
buffer. The caller cannot use the original vector after passing it into either
constructor, regardless of the result.

This keeps construction errors independent of the element type. A caller that
needs to retain separate data must arrange that ownership before the call.
The constructor does not clone elements to preserve a copy.

## Dimensions and emptiness

Dimension queries borrow the container and return values directly. They do
not allocate, change elements, or require bounds on the element type.

| Method | Signature | Meaning |
| --- | --- | --- |
| `Vector::len` | `fn len(&self) -> usize` | Number of elements |
| `Vector::is_empty` | `fn is_empty(&self) -> bool` | Whether the vector has zero elements |
| `Matrix::row_count` | `fn row_count(&self) -> usize` | Number of rows |
| `Matrix::column_count` | `fn column_count(&self) -> usize` | Number of columns |
| `Matrix::is_empty` | `fn is_empty(&self) -> bool` | Whether the matrix has zero elements |

A matrix is empty when at least one of its dimensions is zero. Emptiness does
not change its dimensions: `0 x 3` and `3 x 0` are both empty and keep their
respective row and column counts.

```rust,ignore
let matrix = Matrix::<f64>::from_vec(0, 3, Vec::new())?;
assert_eq!(matrix.row_count(), 0);
assert_eq!(matrix.column_count(), 3);
assert!(matrix.is_empty());

let vector = Vector::<f64>::from_vec(Vec::new());
assert_eq!(vector.len(), 0);
assert!(vector.is_empty());
```

## Element access and mutation

All indices are zero-based `usize` values. Matrix methods take the row first,
then the column. Checked methods return `Result`; the success value borrows
one element from the container.

| Method | Receiver | Coordinates | Return type |
| --- | --- | --- | --- |
| `Vector::get` | `&self` | `index: usize` | `Result<&T, VectorAccessError>` |
| `Vector::get_mut` | `&mut self` | `index: usize` | `Result<&mut T, VectorAccessError>` |
| `Matrix::get` | `&self` | `row: usize, col: usize` | `Result<&T, MatrixAccessError>` |
| `Matrix::get_mut` | `&mut self` | `row: usize, col: usize` | `Result<&mut T, MatrixAccessError>` |

A vector index is valid exactly when it is less than the vector length. A
matrix coordinate is valid exactly when `row < rows` and `col < cols`.
Validate the logical coordinates before calculating a storage offset. For
example, `(0, 3)` is invalid for a `2 x 3` matrix even though the next row
contains an element at linear offset 3. Empty containers have no valid element
indices.

Out-of-bounds checked access returns a structured error containing the supplied
index and length, or both supplied coordinates and both matrix dimensions.
The failed access leaves the container unchanged. These methods neither
allocate a buffer nor clone elements and impose no numeric, `Copy`, or `Clone`
bounds on `T`.

The returned reference is tied to the receiver borrow. A mutable reference
allows replacing or modifying the element while preserving container shape
and length. It is an ordinary safe Rust reference and follows Rust's lifetime
and borrowing rules. Arbitrary element changes are valid because base
containers impose no numerical restrictions on their elements.
[References and borrowing](https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html)

### Indexing

Vectors implement `Index<usize>` and `IndexMut<usize>`. Matrices implement
`Index<(usize, usize)>` and `IndexMut<(usize, usize)>`. The element output type
is `T`. They use the same zero-based logical coordinates as checked
access. Out-of-bounds indexing panics; a failed bounds check performs no
element mutation.

Both checked access and indexing support element mutation:

```rust,ignore
let mut matrix = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;

assert_eq!(*matrix.get(1, 0)?, 3.0);
*matrix.get_mut(1, 0)? = 30.0;
assert_eq!(matrix[(1, 0)], 30.0);

matrix[(0, 1)] = 20.0;
```

A caller may also use the borrowed element's own methods:

```rust,ignore
let mut names = Vector::from_vec(vec![String::from("entry")]);
names.get_mut(0)?.push_str(" updated");
```

## Exact equality

Each container implements `PartialEq` when `T: PartialEq`, comparing
containers with the same element type. Vectors require equal lengths and
pairwise equal elements. Matrices require equal row and column counts and
pairwise equal elements at corresponding logical coordinates.

For `f64`, signed zeros compare equal and NaN compares unequal, including to
itself. Empty matrices with different shapes compare unequal. Exact equality
uses the element type's comparison without numerical tolerances. Approximate
comparison has its own [numerical contract](numerics.md#equality).

## Structural errors

The structural error types are non-generic public enums. Each implements
`Debug`, `Display`, and `std::error::Error` and is marked `#[non_exhaustive]`.
Their fields provide machine-readable diagnostics. `Display` provides a
human-readable description; its exact wording is not a stable parsing format.
The structural errors have no underlying source error.

```rust,ignore
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixConstructionError {
    SizeOverflow {
        rows: usize,
        cols: usize,
    },
    ElementCountMismatch {
        rows: usize,
        cols: usize,
        expected: usize,
        actual: usize,
    },
}

#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixAccessError {
    OutOfBounds {
        row: usize,
        col: usize,
        rows: usize,
        cols: usize,
    },
}

#[derive(Debug)]
#[non_exhaustive]
pub enum VectorAccessError {
    OutOfBounds {
        index: usize,
        len: usize,
    },
}
```

`Matrix::get` and `Matrix::get_mut` return `MatrixAccessError::OutOfBounds`
whenever either coordinate is invalid. The variant includes both supplied
coordinates and both dimensions, including when both coordinates are invalid.
The corresponding vector methods return `VectorAccessError::OutOfBounds`.

A length mismatch for a `2 x 3` matrix with four input elements is represented
as follows:

```rust,ignore
MatrixConstructionError::ElementCountMismatch {
    rows: 2,
    cols: 3,
    expected: 6,
    actual: 4,
}
```

## Allocation

The `from_vec` constructors reuse the input vector's storage. They do
not allocate a new element buffer. The input vector's allocation belongs to
the caller and happens before the constructor call.

Numerical operations that create output or temporary buffers use fallible
reservation and return reported failures through their typed errors. This
includes the v0.1 initializers and algorithms. The guarantee and its limits
are specified in [ADR 0011](adr/0011-fallible-buffer-allocation.md).

### Allocation errors

`AllocationError` is a common non-generic error type for failures to create
library-owned numerical buffers. It implements `Debug`, `Display`, and `std::error::Error`
and follows the non-exhaustive enum policy.

```rust,ignore
#[derive(Debug)]
#[non_exhaustive]
pub enum AllocationError {
    BufferTooLarge {
        element_count: usize,
        element_size: usize,
    },
    ReservationFailed {
        element_count: usize,
        element_size: usize,
        source: std::collections::TryReserveError,
    },
}
```

`element_count` is the requested number of elements in the new buffer;
`element_size` is the size of one element in bytes. `BufferTooLarge` describes
a request exceeding the representable allocation layout. `ReservationFailed`
preserves an error reported by fallible reservation after layout validation.
Its `Error::source()` exposes the stored `TryReserveError`; `BufferTooLarge`
has no underlying source error. Constructing either variant requires no heap
allocation. Diagnostic message wording is not a stable parsing format.

An operation with only allocation failures returns `AllocationError` directly.
Operations with additional failure domains wrap it in their domain-specific
errors. Each operation specifies its error type and validation precedence.

### New-buffer validation

For an operation that needs new buffers:

1. Validate input shapes and compute the required element counts with checked
   arithmetic. A matrix dimension product that does not fit in `usize` is a
   structural size error, before any reservation attempt.
2. Validate the layouts of the required buffers. A buffer with element type
   `T` and count `n` is representable when `std::alloc::Layout::array::<T>(n)`
   succeeds. Otherwise return `AllocationError::BufferTooLarge` with `n` and
   `std::mem::size_of::<T>()`.
3. Reserve the buffers fallibly. If reservation returns an error, return
   `AllocationError::ReservationFailed` with the request data and original
   `TryReserveError`. Release any temporary buffers already created and
   preserve the operation's inputs.

Apply the count and layout checks to all buffers whose requirements are known
before starting reservation. Each operation defines the order of its input
checks and buffer checks when several are invalid. Keep writes within the
reserved capacity when filling the buffers. The allocation rule applies to
copies and temporary storage as well as result buffers.

Array layout validation checks arithmetic overflow and Rust's per-allocation
size limit of `isize::MAX` bytes. A zero-length buffer has a valid zero-byte
layout. Zero-sized element types also have zero-byte layouts regardless of
element count; their logical shape must still pass the checked element-count
rules. [Layout::array](https://doc.rust-lang.org/std/alloc/struct.Layout.html#method.array)

Examples for an `f64` output buffer:

| Request | Validation result |
| --- | --- |
| Zero elements | Valid zero-byte layout; no element-storage allocation needed |
| Six elements | Valid 48-byte layout; reservation may succeed or return an error |
| `(isize::MAX as usize) / 8 + 1` elements | `BufferTooLarge`, before any reservation attempt |
