# LU factorization, solve, and residual checking

This is the v0.1 contract. LU factorization, factor access, and pivot-state conversion are implemented. Solves and residual checking are specified but not implemented yet. These numerical APIs require the `linalg` feature and operate on `f64`. Generic containers retain their existing [structural contract](container-api.md).

## Public types and paths

The crate root exports `Lu<S = AnyPivots>`, `NonZeroPivots`, `AnyPivots`, and the sealed `LuMode` trait. The solve and residual specification additionally defines root exports `SolveMode<Solver>`, `NoResidualCheck`, `CheckResidual`, `CheckResidualAgainst<'a>`, `ResidualTolerance`, `ResidualCheckedSolution`, `ResidualReport`, and `ResidualProgress`. `Lu` contains `f64` factors; its parameter represents the pivot invariant. Other scalar types require separate operation-level numerical contracts.

The `calciria::error` module exports `LuError`, `LuConversionError`, and `LuStage`. The specified solve and residual errors use the same module: `SolveError`, `CheckedSolveError`, `ResidualToleranceError`, `ResidualCheckError`, `ResidualEvaluationError`, `SolveStage`, and `ResidualStage`. `AllocationError` keeps its existing path and contract.

The signatures below are specifications, not runnable examples. All invariant-bearing fields are private. `Lu`, checked solutions, and their reports expose no mutable access to their contents. `Lu` and `ResidualCheckedSolution` implement `Debug`; the marker types `NonZeroPivots` and `AnyPivots` implement `Copy`, `Clone`, and `Debug`. Implementations and seals remain private.

## LU states and ownership

`Lu<AnyPivots>` owns finite factors and a row permutation. Its computed upper-triangular diagonal may contain zeros. `Lu<NonZeroPivots>` additionally guarantees that every stored upper-triangular diagonal entry compares unequal to `0.0`. Both signs of zero count as zero. The threshold is exactly zero; there is no near-zero cutoff or conditioning test.

The general state is the default type parameter and the result of `Matrix::lu`. `Matrix::lu_using(AnyPivots)` selects it explicitly; `Matrix::lu_using(NonZeroPivots)` selects strict construction. `LuMode::PivotState` determines the returned state at compile time. External implementations of `LuMode` are prohibited. Only `Lu<NonZeroPivots>` provides solve methods. General factorization supports inspection and a consuming transition to the strict state.

| Receiver | Signature | Meaning |
| --- | --- | --- |
| `Matrix<f64>` | `fn lu(&self) -> Result<Lu<AnyPivots>, LuError>` | Factorize, retaining zero pivots |
| `Matrix<f64>` | `fn lu_using<M: LuMode>(&self, mode: M) -> Result<Lu<M::PivotState>, LuError>` | Select general or strict construction explicitly |
| `Matrix<f64>` | `fn lu_allowing_zero_pivots(&self) -> Result<Lu<AnyPivots>, LuError>` | Factorize, retaining zero pivots |
| Either LU state | `fn dimension(&self) -> usize` | Order of the square factorization |
| Either LU state | `fn lower(&self) -> Result<Matrix<f64>, AllocationError>` | Return a fresh unit lower-triangular matrix |
| Either LU state | `fn upper(&self) -> Result<Matrix<f64>, AllocationError>` | Return a fresh upper-triangular matrix |
| Either LU state | `fn permutation(&self) -> impl ExactSizeIterator<Item = usize> + '_` | Borrow and traverse the row permutation |
| `Lu<AnyPivots>` | `fn into_nonzero_pivots(self) -> Result<Lu<NonZeroPivots>, LuConversionError>` | Validate the stored diagonal without refactorization |

Factorization preserves the source matrix and owns its computed factors and permutation independently of the source's lifetime and later mutations. It does not retain the original matrix. Extraction copies the requested factor; changing an extracted matrix cannot change the LU object. The lower factor has ones on its diagonal and positive zeros above it; the upper factor has positive zeros below its diagonal. Values in the other positions are the stored factors, without additional arithmetic.

The permutation iterator yields `p[0]` through `p[n-1]`, each original row index exactly once. Its convention is `(P * A)[i,j] = A[p[i],j]`, so the mathematical factorization is `P * A = L * U`. Solving uses `(P * b)[i] = b[p[i]]`. This convention does not assert exact reconstruction by rounded factors.

The consuming state transition examines the stored diagonal in ascending order. On success it reuses the same factors and permutation without copying or allocation. On failure it returns the first zero-diagonal index and the unchanged original `Lu<AnyPivots>`. It does not recheck conditioning or repeat factorization. The empty `0 x 0` factorization satisfies both states.

## Solve methods and policy types

```rust,ignore
impl Matrix<f64> {
    pub fn solve(&self, rhs: &Vector<f64>)
        -> Result<Vector<f64>, SolveError>;

    pub fn solve_using<M>(&self, rhs: &Vector<f64>, mode: M)
        -> Result<M::Output, M::Error>
    where
        M: SolveMode<Self>;
}

impl Lu<NonZeroPivots> {
    pub fn solve(&self, rhs: &Vector<f64>)
        -> Result<Vector<f64>, SolveError>;

    pub fn solve_using<M>(&self, rhs: &Vector<f64>, mode: M)
        -> Result<M::Output, M::Error>
    where
        M: SolveMode<Self>;
}

pub trait SolveMode<Solver>: private::SealedSolveMode<Solver> {
    type Output;
    type Error: std::error::Error;
}

impl CheckResidual {
    pub fn new(tolerance: ResidualTolerance) -> Self;

    pub fn against<'a>(self, matrix: &'a Matrix<f64>)
        -> CheckResidualAgainst<'a>;
}

impl<'a> CheckResidualAgainst<'a> {
    pub fn check(&self, rhs: &Vector<f64>, candidate: Vector<f64>)
        -> Result<ResidualCheckedSolution, ResidualCheckError>;
}
```

The name `private` above denotes an inaccessible implementation module. External code cannot implement `SolveMode` or its seal. The supported implementations are exactly:

| Solver | Policy | `Output` | `Error` |
| --- | --- | --- | --- |
| `Matrix<f64>` | `NoResidualCheck` | `Vector<f64>` | `SolveError` |
| `Lu<NonZeroPivots>` | `NoResidualCheck` | `Vector<f64>` | `SolveError` |
| `Matrix<f64>` | `CheckResidual` | `ResidualCheckedSolution` | `CheckedSolveError` |
| `Lu<NonZeroPivots>` | `CheckResidualAgainst<'a>` | `ResidualCheckedSolution` | `CheckedSolveError` |

`NoResidualCheck` is a public unit struct. `CheckResidual` stores a validated tolerance; `CheckResidualAgainst` additionally borrows the reference matrix. These policy values implement `Copy`, `Clone`, and `Debug`. They select a result type through their type, rather than a runtime enum discriminant. `solve(rhs)` delegates to `solve_using(rhs, NoResidualCheck)` with identical validation, allocation, and numerical behavior.

Every solve validates dimensions, finite inputs, and detected non-finite arithmetic. `NoResidualCheck` omits only the residual calculation. A one-shot matrix solve factorizes through the strict path and uses the same triangular solver as a reusable strict LU.

For `Matrix::solve_using` with `CheckResidual`, the reference system is the receiver and `rhs`. For an LU checked solve, `CheckResidual::new(tolerance).against(&matrix)` supplies the reference matrix explicitly. It must have the LU dimension on both axes. The checker verifies the supplied matrix and right-hand side; it does not prove that the matrix was the LU's source. The LU factors are not used to reconstruct a substitute reference matrix.

`CheckResidual::new(tolerance).against(&matrix).check(&rhs, candidate)` checks an already computed candidate without factorization. This independent operation accepts a rectangular `m x n` matrix, an `m`-element right-hand side, and an `n`-element candidate. It consumes the candidate, returns the same owned vector inside a checked result on success, and preserves it in every error variant. It does not modify, copy, or replace candidate elements.

## Tolerance and checked results

```rust,ignore
impl ResidualTolerance {
    pub fn new(value: f64) -> Result<Self, ResidualToleranceError>;
    pub fn value(self) -> f64;
}

impl ResidualCheckedSolution {
    pub fn vector(&self) -> &Vector<f64>;
    pub fn report(&self) -> &ResidualReport;
    pub fn into_vector(self) -> Vector<f64>;
}

impl ResidualReport {
    pub fn eta(&self) -> f64;
    pub fn tolerance(&self) -> ResidualTolerance;
    pub fn worst_row(&self) -> Option<usize>;
}

impl ResidualProgress {
    pub fn completed_rows(&self) -> usize;
    pub fn max_eta(&self) -> Option<f64>;
    pub fn worst_row(&self) -> Option<usize>;
}
```

`ResidualTolerance` accepts exactly finite values in `[0, 1)`. It accepts either sign of zero and stores zero as positive zero. It has no default. It implements `Copy`, `Clone`, `Debug`, and `PartialEq`; `value` returns the validated value.

`ResidualReport` describes a completed evaluation of all rows: finite nonnegative `eta`, the tolerance used, and the zero-based row attaining the maximum. Equal maxima choose the smallest row index. An empty set of rows has positive-zero `eta` and `worst_row() == None`; any nonempty completed system has `Some(row)`, including an all-zero residual. Reports implement `Copy`, `Clone`, and `Debug`, and have no public constructor or mutator.

`ResidualProgress` describes only the fully completed prefix of rows before a numerical failure. With zero completed rows, both optional fields are `None`. Otherwise they give the prefix maximum and its smallest attaining row. This is not a report for the entire system and is not substituted for its `eta`. Progress values implement `Copy`, `Clone`, and `Debug`.

`ResidualCheckedSolution` owns a finite candidate that passed the specified computed residual test, together with its complete report. Borrowing its vector is read-only. Consuming `into_vector` returns the owned vector and discards the checked wrapper. The result retains no borrow or copy of the input matrix or right-hand side: its report refers to their values at evaluation time. Subsequent mutation of those external containers does not make the report a claim about their new values.

## Validation and allocation order

All shape checks precede any element inspection. Finite-input checks precede layout validation, reservation, factorization, and solve arithmetic. Finite scans use matrix row-major logical order and vector ascending index order, returning the first invalid element in the specified input order. NaN and either infinity are invalid. Signed zero and finite subnormal inputs are valid.

| Operation | Shape checks, in order | Finite scans, in order | New buffers |
| --- | --- | --- | --- |
| Matrix LU, any policy | Matrix must be square | Matrix | Factor elements, permutation |
| Matrix solve, either policy | Matrix must be square; right-hand side length must equal its order | Matrix, right-hand side | Factor elements, permutation, solution |
| Raw strict-LU solve | Right-hand side length must equal LU dimension | Right-hand side | Solution |
| Checked strict-LU solve | Reference matrix must be `n x n`; right-hand side length must be `n` | Reference matrix, right-hand side | Solution |
| Independent residual check | Right-hand side length must equal matrix rows; candidate length must equal matrix columns | Matrix, right-hand side, candidate | None |

LU factors and permutation remain immutable and were validated by construction; reusable solve does not rescan them as external inputs. Checked solves validate the reference inputs before allocating or computing a candidate. The resulting candidate is then subject to the same residual evaluation as independent checking; internal helpers may reuse established shape and finite-input facts without changing error precedence.

An independent check scans every candidate element even when the matrix has zero rows. Zero columns do not skip finite validation of a nonempty right-hand side. A shape mismatch takes precedence over any non-finite value or arithmetic failure in any input.

Every output, factor copy, and temporary buffer follows the [fallible allocation contract](container-api.md#allocation). Required counts are obtained with checked arithmetic or from an existing validated container shape. All known buffer layouts are checked before the first reservation, in this order: factor `f64` elements, permutation `usize` elements, then solution `f64` elements when required. Factorization reserves its factor and permutation buffers before computing factors. A one-shot solve reserves these two buffers, factorizes, then reserves the solution buffer and performs triangular solve. Its solution layout is therefore checked before factorization, while solution reservation occurs only after successful factorization. Reusable solve reserves only its solution. Extracting either factor validates and reserves its `n * n` result buffer. Zero-length buffers need no element-storage allocation.

Reservation or factorization failures release already-created temporary buffers and preserve borrowed inputs. In a one-shot solve, layout and reservation failures use `SolveError::Allocation`; `SolveError::Factorization` wraps only a zero-pivot or numerical-arithmetic failure. Constructing errors, performing state conversion, reading reports, and moving an owned candidate into an error require no new heap allocation. `AllocationError::ReservationFailed` retains the reported reservation error; the allocation policy does not promise recovery from an allocator or operating-system abort.

## Factorization arithmetic

At step `k`, choose the largest absolute value in the working column at rows `k..n`. Ties choose the smallest current row index. Swap complete working rows, including earlier lower-factor entries, and swap the matching permutation entries.

If the selected pivot compares equal to zero, strict factorization returns `LuError::ZeroPivot { step: k }`. General factorization stores positive-zero lower multipliers below that pivot and skips elimination for this column. The selected maximum being zero means all remaining entries in that working column compare equal to zero. Later columns are still processed.

For a nonzero pivot, form each lower multiplier by ordinary `f64` division. Update the trailing submatrix with separately rounded multiplication and subtraction: `a[i,j] - multiplier * a[k,j]`. Visit affected rows and columns in ascending order. Do not fuse multiplication and subtraction. Check each division, product, and subtraction result for finiteness before using it further. The first detected non-finite result terminates factorization with its step and working coordinates.

Ordinary finite underflow, including a nonzero mathematical result rounded to zero, is permitted during factorization. A resulting computed zero pivot follows the selected state policy. Successful strict construction establishes nonzero computed pivots, not a proof of nonsingularity of the exact input matrix or a conditioning bound.

## Triangular solve arithmetic

Initialize the result buffer with `P * b`. Use it in place for forward substitution through the unit lower factor and backward substitution through the upper factor; borrowed factors and inputs remain unchanged.

For forward row `i`, accumulate `[b[p[i]], -L[i,0] * y[0], ..., -L[i,i-1] * y[i-1]]` directly with Neumaier compensation. Process rows in ascending order and terms in ascending column order. The corrected sum is `y[i]`; the unit lower diagonal requires no division.

For backward row `i`, accumulate `[y[i], -U[i,i+1] * x[i+1], ..., -U[i,n-1] * x[n-1]]` directly with the same compensation, then divide the corrected sum by `U[i,i]`. Process rows in descending order and each row's terms in ascending column order. Products are rounded separately before accumulation. Do not compute a rounded dot product and subsequently subtract it from the right-hand side.

For each Neumaier accumulator, start its main sum and correction at positive zero. For a term `v`, compute `t = sum + v`; the correction contribution is `(sum - t) + v` when `abs(sum) >= abs(v)`, otherwise `(v - t) + sum`. Add that contribution to the correction, then replace the main sum with `t`. Finish by adding the correction to the main sum. Each subtraction and addition in this sequence is ordinary `f64` arithmetic and is checked for finiteness, as are products and the upper-diagonal division.

Detected non-finite arithmetic returns `SolveError::NonFiniteComputation`. Compensation is never disabled as a fallback. Finite underflow is permitted in solving, as in factorization. A raw successful result contains only finite elements; it does not establish a residual bound. If solve fails before a complete finite candidate exists, its partially written result buffer is dropped rather than returned as a solution.

## Residual criterion

For a matrix with `m` rows and `n` columns, define the mathematical componentwise residual measure on the stored inputs by

\\[
r_i = b_i - \sum_{j=0}^{n-1} a_{ij}x_j,
\qquad
d_i = |b_i| + \sum_{j=0}^{n-1}|a_{ij}|\,|x_j|,
\qquad
\eta_c = \max_{0\le i<m} \frac{|r_i|}{d_i}.
\\]

A mathematically zero denominator has zero numerator and contributes zero. The maximum over no rows is zero. This measure normalizes each equation by its own terms. In exact arithmetic it is invariant under independent nonzero scaling of the equations. A small componentwise backward error does not by itself imply a small forward error; conditioning also matters. See the [LAPACK discussion of normwise and componentwise backward errors](https://netlib.org/lapack/lug/node81.html).

Acceptance uses the computed `f64` diagnostic specified below: `eta <= tolerance.value()`. The mathematical expression is a reference for interpretation, not a claim that the diagnostic is its exact value. Tolerance equality passes. The checker examines every row to obtain the complete maximum even after an earlier row exceeds tolerance. A later numerical failure takes precedence over a tolerance failure because a complete diagnostic was not obtained.

### Computed diagnostic and range failures

Evaluate rows in ascending order, with two passes through each row and O(1) temporary scalar storage:

1. Initialize `scale = abs(b[i])`. In ascending column order, compute ordinary rounded products `p[j] = a[i,j] * x[j]`. Reject a non-finite product. Reject a zero product when both factors compare unequal to zero. Update `scale` with the maximum of its current value and `abs(p[j])`. With zero columns the scale remains `abs(b[i])`.
2. If `scale == 0.0`, the row contributes positive zero. Otherwise compute `b_scaled = b[i] / scale`. Reject a non-finite result or a zero result from nonzero `b[i]`. Initialize separate Neumaier accumulators for the numerator and denominator with `b_scaled` and `abs(b_scaled)`, respectively.
3. Recompute the same ordinary rounded products in ascending column order, with the same product checks. Compute `p_scaled = p[j] / scale`; reject non-finite values and any nonzero product that scales to zero. Add `-p_scaled` to the numerator accumulator and `abs(p_scaled)` to the denominator accumulator. Check every arithmetic intermediate and correction for finiteness. Use the same Neumaier sequence as triangular solve.
4. Finish both accumulators and check the final corrected sums for finiteness. Let `num = abs(numerator_sum + numerator_correction)` and `den = denominator_sum + denominator_correction`. Compute `eta_i = num / den`, checking finiteness. If `num` is nonzero and the quotient is zero, return a range error. A zero quotient is otherwise normalized to positive zero. Update the complete-row maximum without clamping the computed value.

The largest scaled magnitude is one whenever `scale` is positive, so the positive-term denominator has a positive contribution. Only the `scale == 0.0` branch applies the zero-over-zero convention. In particular, a failed product or scaling operation must not be reinterpreted as a zero row.

The two product passes use immutable inputs and the same separately rounded multiplication. No row buffer is allocated. Neither the unscaled residual nor the unscaled denominator is reconstructed. For `t = 2^1022`, `a = [3t]`, `x = [1]`, and `b = 2t`, the mathematical denominator `5t` exceeds the finite range while the ratio is `1/5`; row normalization permits a finite computed ratio.

An original product that overflows still fails before scaling. Nonzero subnormal products and scaled terms are allowed, although their relative rounding error can be large. The explicit disappear-to-zero checks are stricter than ordinary factorization and solving; they do not detect every rounding loss. Separately rounded products can lose information before summation, and scaling can round distinct terms to the same value. Compensation and scaling do not promise an exact residual, universal successful evaluation for finite inputs, correctly rounded diagnostics, or bitwise reproducibility across supported builds and targets.

The first numerical failure stops evaluation. Its progress contains only earlier fully completed rows, excluding every intermediate from the failed row. All failures preserve the candidate unchanged.

### Empty and rectangular systems

| Reference shape | Compatible inputs | Computed result after finite validation |
| --- | --- | --- |
| `0 x 0` | Empty right-hand side and candidate | `eta = 0`, no worst row; accepted |
| `0 x n` | Empty right-hand side, finite candidate of length `n` | `eta = 0`, no worst row; accepted |
| `m x 0`, `m > 0` | Right-hand side length `m`, empty candidate | Zero right-hand-side rows contribute zero; nonzero rows contribute one |
| Any rectangular `m x n` | Right-hand side length `m`, candidate length `n` | Evaluate every equation; no factorization or rank test |

Because tolerance is less than one, an `m x 0` system passes exactly when every right-hand-side element compares equal to zero. For a nonempty all-zero right-hand side its worst row is zero. Zero-row checking still validates all `n` candidate elements. Solving and LU construction remain square operations; only independent candidate checking is rectangular.

## Errors and recovery

Every error type below is a public `#[non_exhaustive]` enum implementing `Debug`, `Display`, and `std::error::Error`. Display wording is not a stable parsing format. Diagnostic stage enums are also non-exhaustive and implement `Copy`, `Clone`, `Debug`, `PartialEq`, and `Eq`. Indices are zero-based. Non-finite payloads retain the observed `f64` value without guaranteeing NaN sign or payload bits.

### Factorization and state conversion

```rust,ignore
#[non_exhaustive]
pub enum LuError {
    NotSquare { rows: usize, cols: usize },
    NonFiniteInput { row: usize, col: usize, value: f64 },
    Allocation { source: AllocationError },
    ZeroPivot { step: usize },
    NonFiniteComputation {
        step: usize,
        row: usize,
        col: usize,
        stage: LuStage,
        value: f64,
    },
}

#[non_exhaustive]
pub enum LuStage {
    MultiplierDivision,
    UpdateProduct,
    UpdateSubtraction,
}

#[non_exhaustive]
pub enum LuConversionError {
    ZeroPivot { index: usize, lu: Lu<AnyPivots> },
}

impl LuConversionError {
    pub fn lu(&self) -> &Lu<AnyPivots>;
    pub fn into_lu(self) -> Lu<AnyPivots>;
}
```

Factorization coordinates refer to the current working matrix after the step's row swap. A multiplier division uses the below-diagonal coordinate `(row, step)`; update stages use the affected trailing coordinate. `LuError::Allocation` exposes its stored allocation error through `Error::source()`. Other factorization variants and `LuConversionError` have no underlying source error. Owning the failed transition's LU is a recovery guarantee, not an error-source relationship.

### Solving

```rust,ignore
#[non_exhaustive]
pub enum SolveError {
    NotSquare { rows: usize, cols: usize },
    RightHandSideLengthMismatch { expected: usize, actual: usize },
    ReferenceMatrixShapeMismatch {
        dimension: usize,
        rows: usize,
        cols: usize,
    },
    NonFiniteMatrix { row: usize, col: usize, value: f64 },
    NonFiniteRightHandSide { index: usize, value: f64 },
    Allocation { source: AllocationError },
    Factorization { source: LuError },
    NonFiniteComputation {
        stage: SolveStage,
        row: usize,
        col: Option<usize>,
        value: f64,
    },
}

#[non_exhaustive]
pub enum SolveStage {
    ForwardProduct,
    ForwardSum,
    ForwardCorrection,
    ForwardResult,
    BackwardProduct,
    BackwardSum,
    BackwardCorrection,
    BackwardResult,
    BackwardDivision,
}

#[non_exhaustive]
pub enum CheckedSolveError {
    Solve { source: SolveError },
    Residual { source: ResidualCheckError },
}

impl CheckedSolveError {
    pub fn candidate(&self) -> Option<&Vector<f64>>;
    pub fn into_candidate(self) -> Option<Vector<f64>>;
}
```

`NonFiniteMatrix` identifies the one-shot receiver or, for checked LU reuse, the explicitly supplied reference matrix. Initial shape, finite-input, and buffer failures use the corresponding direct `SolveError` variants. `Factorization` wraps a zero-pivot or numerical-arithmetic failure from the subsequent factorization stage. The strict LU invariant makes a separate runtime zero-diagonal solve error unnecessary.

For solve arithmetic, `row` is the current triangular-system row. `col` identifies a product term or its accumulation; it is `None` for the initial right-hand-side term, final correction addition, and diagonal division. `Sum` denotes the main sum addition; `Correction` denotes either an intermediate correction expression or its addition to the accumulated correction; `Result` denotes the final main-sum-plus-correction addition. `value` is the first non-finite arithmetic result detected in that stage.

`SolveError::Allocation` and `Factorization` expose their stored errors as sources; other variants have no source. Both `CheckedSolveError` variants expose their stored error as source. Candidate access returns `None` for `Solve` and the owned residual-check candidate for `Residual`. Consuming `into_candidate` discards diagnostics; callers can inspect or pattern-match the error before recovery.

### Tolerance and residual checking

```rust,ignore
#[non_exhaustive]
pub enum ResidualToleranceError {
    InvalidValue { value: f64 },
}

#[non_exhaustive]
pub enum ResidualCheckError {
    RightHandSideLengthMismatch {
        candidate: Vector<f64>,
        expected: usize,
        actual: usize,
    },
    CandidateLengthMismatch {
        candidate: Vector<f64>,
        expected: usize,
        actual: usize,
    },
    NonFiniteMatrix {
        candidate: Vector<f64>,
        row: usize,
        col: usize,
        value: f64,
    },
    NonFiniteRightHandSide {
        candidate: Vector<f64>,
        index: usize,
        value: f64,
    },
    NonFiniteCandidate {
        candidate: Vector<f64>,
        index: usize,
        value: f64,
    },
    Numerical {
        candidate: Vector<f64>,
        tolerance: ResidualTolerance,
        progress: ResidualProgress,
        source: ResidualEvaluationError,
    },
    ToleranceExceeded {
        candidate: Vector<f64>,
        report: ResidualReport,
    },
}

impl ResidualCheckError {
    pub fn candidate(&self) -> &Vector<f64>;
    pub fn into_candidate(self) -> Vector<f64>;
}

#[non_exhaustive]
pub enum ResidualEvaluationError {
    NonFinite {
        row: usize,
        col: Option<usize>,
        stage: ResidualStage,
        value: f64,
    },
    UnderflowToZero {
        row: usize,
        col: Option<usize>,
        stage: ResidualStage,
    },
}

#[non_exhaustive]
pub enum ResidualStage {
    Product,
    RightHandSideScaling,
    ProductScaling,
    NumeratorSum,
    NumeratorCorrection,
    NumeratorResult,
    DenominatorSum,
    DenominatorCorrection,
    DenominatorResult,
    Ratio,
}
```

`ResidualCheckError::Numerical` exposes its `ResidualEvaluationError` as source. Other residual-check variants, tolerance errors, and evaluation errors have no source. The candidate is never an error source. Every residual-check error owns it even when its dimensions or elements were invalid before any evaluation. No candidate exists to preserve if constructing the tolerance itself fails before a check call.

Residual numerical coordinates refer to the supplied reference matrix. `col` is `Some(j)` for a product, its scaling, or accumulation of its term; it is `None` for right-hand-side scaling or accumulation, final corrected sums, and the ratio. `NumeratorCorrection` and `DenominatorCorrection` cover both correction-expression intermediates and correction updates. `UnderflowToZero` is used only for `Product`, `RightHandSideScaling`, `ProductScaling`, or `Ratio`, under the explicit nonzero-predecessor conditions above.

`ToleranceExceeded` contains the complete report with `eta > tolerance.value()` and its global worst row. A `Numerical` error contains the tolerance, failed stage and coordinates, observed non-finite value when applicable, and completed-prefix progress. Shape and finite-input errors do not fabricate residual diagnostics.

## Resource costs and verification

| Operation | Worst-case time | Owned result and additional storage |
| --- | --- | --- |
| Factorization | O(n^3 + n^2) | O(n^2 + n) factors and permutation |
| General-to-strict transition | O(n) | Reuses ownership; O(1) additional space |
| Either factor extraction | O(n^2) | Fresh O(n^2) matrix |
| Permutation iteration | O(n) for a complete traversal | O(1), borrowing existing storage |
| Reusable raw solve | O(n^2 + n) | Fresh O(n) candidate; O(1) other workspace |
| One-shot raw solve | O(n^3 + n^2 + n) | O(n^2 + n) temporary factors/permutation and O(n) candidate |
| Independent `m x n` residual check | O(m*n + m + n) | Reuses the candidate; O(1) additional space |
| Checked solve | Raw solve cost plus its square residual check | No residual-check buffer |

The additive `m` and `n` terms include finite validation for zero-column and zero-row matrices. Report and error payloads use fixed-size diagnostic data and existing owned buffers. An immutable borrowed input is preserved on every success and failure path.

The [LU and solve verification contract](lu-verification.md) specifies independent references, numerical measures, fixture budgets, and required cases. Coverage includes permutation reconstruction, both pivot states and consuming recovery, exact zeros and tiny nonzero pivots, cancellation and conditioning, triangular-solve finite failures, residual acceptance boundaries and range failures, rectangular and empty checking, candidate preservation, allocation precedence, and compile-fail checks for unavailable state or policy operations. Numerical assertions and fixtures follow the [testing policy](testing.md). The [benchmarking policy](benchmarking.md) distinguishes factorization, one-shot solve, reused solve, and checked evaluation costs.
