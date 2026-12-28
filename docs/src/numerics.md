# Numerical contracts

These requirements apply to the planned v0.1 algorithms. See the [scope
and implementation status](overview.md).

## Scalars and basic operations

The v0.1 numerical methods operate on `f64`. Container construction, shape,
access, and exact equality remain generic where the element type supports the
operation. The [architecture](architecture.md) defines container shapes and
the public API boundaries.

A matrix or vector may contain finite values, signed zeros, infinities, and
NaNs. Basic arithmetic follows Rust's floating-point semantics. An incompatible
shape produces an error. Overflow can produce a successful result containing
infinity. Numerical results must satisfy their documented error bounds across
supported builds and targets. Bit-level reproducibility requires an explicit
operation-specific guarantee. [Rust documentation for f64](https://doc.rust-lang.org/stable/std/primitive.f64.html)

The [element-wise arithmetic contract](arithmetic.md) specifies `add`, `sub`,
and `scale`, their shape checks, allocation errors, and scalar behavior.
The [vector reduction contract](vector-reductions.md) specifies compensated
`dot`, scaled `norm_l2`, explicit uncompensated and unscaled alternatives,
non-finite values, and the limits of their accuracy.
[Matrix products](matrix-products.md) apply the selected dot-product contract
independently to each output element, with checked shapes and result allocation.

## Equality

Exact equality requires equal shapes or lengths and element-wise equality.
For `f64`, positive and negative zero compare equal, and NaN compares
unequal to every value, including itself.

Approximate comparison takes explicit absolute and relative tolerances in a
validated `ComparisonTolerance`. Its symmetric finite rule is
`abs(a - b) <= max(absolute, relative * max(abs(a), abs(b)))`, evaluated with
the documented subtraction and normalized-division sequence. The absolute
tolerance is finite and nonnegative; the relative tolerance is finite and in
`[0, 1)`. NaN is never close; an infinity is close only to an infinity of the
same sign. Shape mismatches return typed errors. See the
[approximate comparison contract](comparison.md) for floating-point evaluation,
empty shapes, and element-wise semantics.

## LU factorization and linear systems

The [v0.1 LU and solve specification](lu-solve.md) defines square
partial-pivot factorization with owned factors and permutation information.
Factorization and pivot-state conversion are implemented; solves and residual
checking remain specified. General factors may contain computed zero pivots; the strict state required by solve excludes them without
an automatic near-zero threshold. Both states require finite factors, and
construction preserves the source matrix. Empty square systems are valid.

Solves return new owned vectors and share one implementation between one-shot
and reusable paths. Dimensions precede finite-input validation, then buffer
allocation and numerical computation. Detected non-finite arithmetic is an
error; a successful numerical result does not establish forward accuracy.

Optional residual checking uses a validated explicit tolerance and the
componentwise backward-error criterion. It computes a scaled, compensated
estimate from the supplied original matrix, right-hand side, and candidate.
A checked value records passage of the computed criterion; it is not an exact
arithmetic certificate. Nonzero values disappearing to zero in specified
verification operations produce a range error. Verification failures preserve
the candidate and available diagnostics. The same checker accepts rectangular
systems independently of LU.

The [verification contract](lu-verification.md) separates exact mathematical
references, floating-point diagnostic behavior, reconstruction, backward
error, and forward error.

## Accuracy and stability

A residual \\(r=b-A\hat{x}\\) measures how closely a computed solution satisfies
the original equations. A scaled residual can characterize backward error,
which measures the perturbation to the inputs that makes the computed result
an exact solution. Forward error measures the distance from the true solution.
Poor conditioning can amplify a small backward error into a large forward
error. A finite solution or a computed factorization can occur even for a
poorly conditioned system. The solver does not promise to detect every
ill-conditioned input. A finite result alone does not certify nonsingularity
or forward accuracy. [LAPACK Users’ Guide on linear equation error bounds](https://netlib.org/lapack/lug/node81.html)

Each algorithm's public documentation must state its assumptions, intended
accuracy, known limitations, and complexity. Verification uses error measures
and tolerances justified for the operation and input class. See
[testing](testing.md) for the numerical test requirements.
