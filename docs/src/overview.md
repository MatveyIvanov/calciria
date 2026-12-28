# Scope

Calciria is an MIT-licensed Rust library for numerical building blocks with
explicit ownership, documented mathematical assumptions, and verifiable
numerical behavior. The Cargo package and crate are named `calciria`. The first
release is planned around dense linear algebra and square linear systems
\\(Ax=b\\). [Calciria repository](https://github.com/MatveyIvanov/calciria)

## Implementation status

The base API provides `Matrix<T = f64>` and `Vector<T = f64>` with owned
storage, construction from a `Vec<T>`, dimension queries, checked access,
indexing, explicit element changes, and exact equality when `T: PartialEq`.
Matrix construction validates the dimensions and input length; empty matrices
retain both dimensions. These capabilities require no feature flags.
With `linalg`, `f64` containers also support zero initialization, identity
matrices, and owned transpose with fallible output allocation. Their behavior
is specified in [initialization and transpose](initialization.md). The feature
also enables [approximate comparison](comparison.md) with validated explicit
tolerances, [element-wise arithmetic](arithmetic.md), and vector
[dot products and Euclidean norms](vector-reductions.md), plus
[matrix and matrix-vector products](matrix-products.md).
[LU factorization](lu-solve.md) provides strict and general pivot states,
owned factor extraction, permutation iteration, and a consuming transition
that preserves the general factorization on failure. Construction preserves
the source matrix and rejects non-finite inputs and detected non-finite
arithmetic. Solves and residual checking remain specified but unimplemented.
The [verification contract](lu-verification.md) defines independent reference
cases for these numerical operations.

## Planned v0.1 capabilities

| Area | Scope |
| --- | --- |
| Containers | Owning `Matrix<T = f64>` and `Vector<T = f64>` with runtime dimensions |
| Construction and access | Construction from data, dimension queries, checked access, indexing, explicit element changes |
| Initialization | Zero matrices and vectors and identity matrices for `f64` |
| Matrix operations | Addition, subtraction, scalar multiplication, matrix multiplication, matrix-vector multiplication, transpose |
| Vector operations | Addition, subtraction, scalar multiplication, dot product, Euclidean norm |
| Comparison | Exact element-wise equality where supported; separate approximate comparison for `f64` |
| Linear systems | Square LU with partial pivoting, typed pivot guarantees, reusable factors, and a one-shot solve with vector right-hand side and result |
| Residual checking | Optional typed solve verification and independent checks of candidates for square or rectangular systems, with explicit componentwise tolerances |

Storage and access are generic. Numerical operations in v0.1 support `f64`.
Matrix and vector sizes are fixed after construction; their elements may be
changed explicitly. Container-valued arithmetic and transpose produce new owned results. Vector
reductions return scalar values without allocation.

## Extension boundaries

Future scalar types share the generic containers. Each numerical implementation
must specify the scalar operations and precision model it needs. New domains
can introduce their own feature-gated modules and use the existing containers
where the semantics match.

Borrowed views will be distinct types whose lifetimes and mutability describe
their access to existing storage. Output-buffer operations and internal
parallelism require explicit APIs or modes. Their contracts must be designed
before they are introduced.

The [architecture](architecture.md) defines these boundaries. The
[open decisions](open-decisions.md) distinguish unresolved API details from
decisions needed for a release.
