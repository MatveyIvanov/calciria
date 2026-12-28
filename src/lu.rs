use std::marker::PhantomData;

use crate::{
    Matrix, buffer,
    error::{AllocationError, LuConversionError, LuError, LuStage},
};

pub(crate) mod error;

/// A pivot state in which every computed upper-diagonal entry is nonzero.
///
/// This invariant does not certify conditioning or exact nonsingularity.
#[derive(Copy, Clone, Debug)]
pub struct NonZeroPivots;

/// A pivot state that permits computed zeros on the upper diagonal.
#[derive(Copy, Clone, Debug)]
pub struct AnyPivots;

/// A sealed LU policy that determines the computed pivot invariant.
///
/// Implemented by [`AnyPivots`] and [`NonZeroPivots`]. Their associated states
/// are themselves, so the selected policy determines the returned `Lu` type.
///
/// ```compile_fail,E0277
/// use calciria::{AnyPivots, LuMode};
/// struct External;
/// impl LuMode for External { type PivotState = AnyPivots; }
/// ```
///
/// ```
/// use calciria::{AnyPivots, LuMode, NonZeroPivots};
/// fn accepts_mode<M: LuMode>(_: M) {}
/// accepts_mode(AnyPivots);
/// accepts_mode(NonZeroPivots);
/// ```
pub trait LuMode: private::Sealed {
    /// The invariant established for the returned factorization.
    type PivotState;
}

mod private {
    use super::{AnyPivots, NonZeroPivots};

    pub trait Sealed {
        const ALLOW_ZERO: bool;
    }

    impl Sealed for AnyPivots {
        const ALLOW_ZERO: bool = true;
    }

    impl Sealed for NonZeroPivots {
        const ALLOW_ZERO: bool = false;
    }
}

impl LuMode for AnyPivots {
    type PivotState = AnyPivots;
}
impl LuMode for NonZeroPivots {
    type PivotState = NonZeroPivots;
}

/// An owned, square partial-pivot LU factorization of finite `f64` values.
///
/// Requires `linalg`. The permutation satisfies `P * A = L * U` mathematically:
/// row `i` of `P * A` is original row `permutation()[i]`. Rounded factors need
/// not reconstruct the input exactly. The source matrix is preserved and is
/// not retained by the factorization.
///
/// The default [`AnyPivots`] state permits computed zero pivots. The
/// explicitly selected [`NonZeroPivots`] state excludes them. Neither state certifies conditioning or
/// nonsingularity in exact arithmetic. Both states expose owned factor copies
/// and a borrowed permutation iterator without mutable access to stored data.
///
/// # Examples
///
/// ```
/// use calciria::{Lu, Matrix, NonZeroPivots};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let lu: Lu<NonZeroPivots> = {
///     let matrix = Matrix::from_vec(2, 2, vec![1.0, 2.0, 4.0, 3.0])?;
///     matrix.lu_using(NonZeroPivots)?
/// };
/// assert_eq!(lu.permutation().collect::<Vec<_>>(), [1, 0]);
/// assert_eq!(lu.lower()?[(1, 0)], 0.25);
/// assert_eq!(lu.upper()?[(1, 1)], 1.25);
/// let mut extracted = lu.upper()?;
/// extracted[(0, 0)] = 100.0;
/// assert_eq!(lu.upper()?[(0, 0)], 4.0);
/// # Ok(())
/// # }
/// ```
///
/// Stored factors cannot be mutated through public fields.
///
/// ```compile_fail,E0616
/// use calciria::Matrix;
/// let mut lu = Matrix::from_vec(1, 1, vec![1.0]).unwrap().lu().unwrap();
/// lu.factors[0] = 0.0;
/// ```
#[derive(Debug)]
pub struct Lu<S = AnyPivots> {
    factors: Vec<f64>,
    permutation: Vec<usize>,
    state: PhantomData<S>,
}

impl Matrix<f64> {
    /// Factorizes a square finite matrix, permitting computed zero pivots.
    ///
    /// Requires `linalg`. Uses partial row pivoting with the largest absolute
    /// remaining column entry; ties choose the first current row. A pivot is
    /// zero exactly when it compares equal to `0.0`, without an epsilon cutoff.
    ///
    /// Multipliers use direct division. Trailing updates use separately rounded
    /// multiplication and subtraction in ascending row and column order. Each
    /// arithmetic result must be finite; finite underflow is permitted. The
    /// returned value guarantees finite factors,
    /// not conditioning or exact nonsingularity.
    ///
    /// Preserves the source on every path. Copies elements and creates a
    /// permutation through fallible allocation; retains no original matrix.
    /// Takes O(n^3 + n^2) time and O(n^2 + n) owned storage.
    ///
    /// # Errors
    ///
    /// Checks squareness, then all input elements in logical row-major order,
    /// then both buffer layouts before either reservation. Reports failures
    /// through [`LuError`]. During factorization the first non-finite
    /// arithmetic result terminates the operation. Zero columns are skipped.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let matrix = Matrix::from_vec(2, 2, vec![4.0, 1.0, 1.0, 3.0])?;
    /// let lu = matrix.lu()?;
    /// assert_eq!(lu.dimension(), 2);
    /// assert_eq!(lu.upper()?[(1, 1)], 2.75);
    /// assert_eq!(matrix[(1, 0)], 1.0);
    /// let empty = Matrix::<f64>::from_vec(0, 0, vec![])?.lu()?;
    /// assert_eq!(empty.dimension(), 0);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Numerical LU is available only for `f64` elements.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    /// let matrix = Matrix::from_vec(1, 1, vec![1_i32]).unwrap();
    /// let lu = matrix.lu();
    /// ```
    pub fn lu(&self) -> Result<Lu<AnyPivots>, LuError> {
        self.lu_using(AnyPivots)
    }

    /// Factorizes with an explicit pivot policy determining the result state.
    ///
    /// `AnyPivots` permits computed zeros; `NonZeroPivots` rejects the first
    /// computed zero with `LuError::ZeroPivot`. Both preserve all finite-input,
    /// arithmetic, allocation, and ownership guarantees of [`lu`](Self::lu).
    ///
    /// # Errors
    ///
    /// Returns [`LuError`] for the failures described by [`lu`](Self::lu),
    /// and for a zero pivot when `NonZeroPivots` is selected.
    ///
    /// ```
    /// use calciria::{AnyPivots, Lu, Matrix, NonZeroPivots};
    /// let matrix = Matrix::from_vec(1, 1, vec![0.0]).unwrap();
    /// let general: Lu = matrix.lu().unwrap();
    /// let explicit: Lu<AnyPivots> = matrix.lu_using(AnyPivots).unwrap();
    /// assert_eq!(general.upper().unwrap(), explicit.upper().unwrap());
    /// assert!(matrix.lu_using(NonZeroPivots).is_err());
    /// ```
    ///
    /// A runtime boolean is not a typed pivot policy.
    ///
    /// ```compile_fail,E0277
    /// use calciria::Matrix;
    /// let matrix = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
    /// let lu = matrix.lu_using(true);
    /// ```
    pub fn lu_using<M: LuMode>(&self, _mode: M) -> Result<Lu<M::PivotState>, LuError> {
        let (factors, permutation) = if M::ALLOW_ZERO {
            factorize::<true>(self, allocate_factors)?
        } else {
            factorize::<false>(self, allocate_factors)?
        };
        Ok(Lu {
            factors,
            permutation,
            state: PhantomData,
        })
    }

    /// Factorizes a square finite matrix, permitting computed zero pivots.
    ///
    /// Has the same pivoting, finite checks, ownership, allocation order, and
    /// complexity as [`lu`](Self::lu). At a zero pivot, stores positive-zero
    /// lower multipliers below it, skips that column's elimination, and
    /// continues with later columns. An empty square matrix is valid.
    ///
    /// # Errors
    ///
    /// Returns [`LuError`] for shape, finite-input, allocation, or detected
    /// non-finite arithmetic failures. A computed zero pivot is not an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{AnyPivots, Lu, Matrix};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let matrix = Matrix::from_vec(2, 2, vec![0.0, 2.0, 0.0, 3.0])?;
    /// let lu: Lu<AnyPivots> = matrix.lu_allowing_zero_pivots()?;
    /// assert_eq!(lu.upper()?[(0, 0)], 0.0);
    /// assert_eq!(lu.upper()?[(1, 1)], 3.0);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// A general factorization does not implicitly acquire the strict state.
    ///
    /// ```compile_fail,E0308
    /// use calciria::{Lu, Matrix, NonZeroPivots};
    /// let matrix = Matrix::from_vec(1, 1, vec![1.0]).unwrap();
    /// let strict: Lu<NonZeroPivots> = matrix.lu_allowing_zero_pivots().unwrap();
    /// ```
    pub fn lu_allowing_zero_pivots(&self) -> Result<Lu<AnyPivots>, LuError> {
        self.lu()
    }
}

impl<S> Lu<S> {
    /// Returns the order of the square factorization without allocation.
    pub fn dimension(&self) -> usize {
        self.permutation.len()
    }

    /// Copies the unit lower-triangular factor into an independent matrix.
    ///
    /// The diagonal is one and entries above it are positive zero. Remaining
    /// entries are the stored multipliers, without additional arithmetic.
    /// Takes O(n^2) time and fresh O(n^2) storage, preserving this factorization.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] if result layout validation or reservation
    /// fails. See [`Lu`] for an ownership and extraction example.
    pub fn lower(&self) -> Result<Matrix<f64>, AllocationError> {
        self.extract(true, buffer::with_capacity)
    }

    /// Copies the upper-triangular factor into an independent matrix.
    ///
    /// Entries below the diagonal are positive zero. Other entries are stored
    /// factor values, without additional arithmetic. Takes O(n^2) time and
    /// fresh O(n^2) storage, preserving this factorization.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] if result layout validation or reservation
    /// fails. See [`Lu`] for an ownership and extraction example.
    pub fn upper(&self) -> Result<Matrix<f64>, AllocationError> {
        self.extract(false, buffer::with_capacity)
    }

    /// Iterates over original row indices in their final working-row order.
    ///
    /// The value at index `i` identifies row `i` of `P * A`. Each source row
    /// occurs once. The iterator borrows existing storage without allocation
    /// and takes O(n) time for a complete traversal.
    ///
    /// ```
    /// use calciria::Matrix;
    /// let lu = Matrix::from_vec(2, 2, vec![1.0, 0.0, 2.0, 1.0]).unwrap().lu().unwrap();
    /// let mut rows = lu.permutation();
    /// assert_eq!(rows.len(), 2);
    /// assert_eq!(rows.next(), Some(1));
    /// assert_eq!(rows.len(), 1);
    /// assert_eq!(rows.next(), Some(0));
    /// ```
    ///
    /// The iterator cannot outlive its factorization.
    ///
    /// ```compile_fail,E0597
    /// use calciria::Matrix;
    /// let rows = {
    ///     let lu = Matrix::from_vec(1, 1, vec![1.0]).unwrap().lu().unwrap();
    ///     lu.permutation()
    /// };
    /// let count = rows.count();
    /// ```
    pub fn permutation(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.permutation.iter().copied()
    }

    fn extract(
        &self,
        lower: bool,
        allocate: impl FnOnce(usize) -> Result<Vec<f64>, AllocationError>,
    ) -> Result<Matrix<f64>, AllocationError> {
        let n = self.dimension();
        let mut elements = allocate(self.factors.len())?;
        for row in 0..n {
            for col in 0..n {
                elements.push(if lower && row == col {
                    1.0
                } else if (lower && row > col) || (!lower && row <= col) {
                    self.factors[row * n + col]
                } else {
                    0.0
                });
            }
        }
        Ok(Matrix::from_vec(n, n, elements)
            .expect("extracted LU factor retains its validated square shape"))
    }
}

impl Lu<AnyPivots> {
    /// Consumes this factorization and validates its stored upper diagonal.
    ///
    /// Scans diagonal entries in ascending order, treating either zero sign as
    /// zero. Takes O(n) time and O(1) additional space. Success reuses the same
    /// factor and permutation buffers without refactorization or allocation.
    ///
    /// # Errors
    ///
    /// Returns [`LuConversionError::ZeroPivot`] with the first zero index and
    /// the unchanged original factorization. It can be recovered through
    /// [`LuConversionError::into_lu`]. No near-zero or conditioning test is made.
    ///
    /// ```
    /// use calciria::Matrix;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let general = Matrix::from_vec(1, 1, vec![2.0])?.lu_allowing_zero_pivots()?;
    /// let strict = general.into_nonzero_pivots()?;
    /// assert_eq!(strict.upper()?[(0, 0)], 2.0);
    /// let general = Matrix::from_vec(1, 1, vec![0.0])?.lu_allowing_zero_pivots()?;
    /// let error = general.into_nonzero_pivots().unwrap_err();
    /// assert_eq!(error.lu().dimension(), 1);
    /// let recovered = error.into_lu();
    /// assert_eq!(recovered.upper()?[(0, 0)], 0.0);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The original binding is moved on either outcome.
    ///
    /// ```compile_fail,E0382
    /// use calciria::Matrix;
    /// let general = Matrix::from_vec(1, 1, vec![0.0]).unwrap().lu_allowing_zero_pivots().unwrap();
    /// let error = general.into_nonzero_pivots().unwrap_err();
    /// let dimension = general.dimension();
    /// ```
    pub fn into_nonzero_pivots(self) -> Result<Lu<NonZeroPivots>, LuConversionError> {
        let n = self.dimension();
        for index in 0..n {
            if self.factors[index * n + index] == 0.0 {
                return Err(LuConversionError::ZeroPivot { index, lu: self });
            }
        }
        Ok(Lu {
            factors: self.factors,
            permutation: self.permutation,
            state: PhantomData,
        })
    }
}

type FactorBuffers = (Vec<f64>, Vec<usize>);

fn factorize<const ALLOW_ZERO: bool>(
    matrix: &Matrix<f64>,
    allocate: impl FnOnce(usize, usize) -> Result<FactorBuffers, AllocationError>,
) -> Result<FactorBuffers, LuError> {
    let n = matrix.row_count();
    if n != matrix.column_count() {
        return Err(LuError::NotSquare {
            rows: n,
            cols: matrix.column_count(),
        });
    }
    for row in 0..n {
        for col in 0..n {
            let value = matrix[(row, col)];
            if !value.is_finite() {
                return Err(LuError::NonFiniteInput { row, col, value });
            }
        }
    }
    // The existing square matrix already establishes that n * n fits usize.
    let (mut factors, mut permutation) = allocate(n * n, n)?;
    for row in 0..n {
        for col in 0..n {
            factors.push(matrix[(row, col)]);
        }
    }
    permutation.extend(0..n);
    for step in 0..n {
        let mut pivot_row = step;
        let mut largest = factors[step * n + step].abs();
        for row in step + 1..n {
            let magnitude = factors[row * n + step].abs();
            if magnitude > largest {
                largest = magnitude;
                pivot_row = row;
            }
        }
        if pivot_row != step {
            for col in 0..n {
                factors.swap(step * n + col, pivot_row * n + col);
            }
            permutation.swap(step, pivot_row);
        }
        let pivot = factors[step * n + step];
        if pivot == 0.0 {
            if !ALLOW_ZERO {
                return Err(LuError::ZeroPivot { step });
            }
            for row in step + 1..n {
                factors[row * n + step] = 0.0;
            }
            continue;
        }
        let (processed, trailing) = factors.split_at_mut((step + 1) * n);
        let pivot_tail = &processed[step * n + step + 1..];
        for (offset, row_values) in trailing.chunks_exact_mut(n).enumerate() {
            let row = step + 1 + offset;
            let multiplier = row_values[step] / pivot;
            finite(multiplier, step, row, step, LuStage::MultiplierDivision)?;
            row_values[step] = multiplier;
            for (offset, (value, &pivot_value)) in row_values[step + 1..]
                .iter_mut()
                .zip(pivot_tail)
                .enumerate()
            {
                let col = step + 1 + offset;
                let product = multiplier * pivot_value;
                finite(product, step, row, col, LuStage::UpdateProduct)?;
                let updated = *value - product;
                finite(updated, step, row, col, LuStage::UpdateSubtraction)?;
                *value = updated;
            }
        }
    }
    Ok((factors, permutation))
}

fn finite(value: f64, step: usize, row: usize, col: usize, stage: LuStage) -> Result<(), LuError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(LuError::NonFiniteComputation {
            step,
            row,
            col,
            stage,
            value,
        })
    }
}

fn allocate_factors(
    element_count: usize,
    dimension: usize,
) -> Result<FactorBuffers, AllocationError> {
    allocate_factors_using(
        element_count,
        dimension,
        buffer::with_capacity,
        buffer::with_capacity,
    )
}

fn allocate_factors_using(
    element_count: usize,
    dimension: usize,
    reserve_factors: impl FnOnce(usize) -> Result<Vec<f64>, AllocationError>,
    reserve_permutation: impl FnOnce(usize) -> Result<Vec<usize>, AllocationError>,
) -> Result<FactorBuffers, AllocationError> {
    buffer::validate_layout::<f64>(element_count)?;
    buffer::validate_layout::<usize>(dimension)?;
    Ok((
        reserve_factors(element_count)?,
        reserve_permutation(dimension)?,
    ))
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, error::Error, mem::size_of};

    use super::*;
    use crate::{buffer, error::LuStage};

    fn reservation_error<T>(element_count: usize) -> AllocationError {
        AllocationError::ReservationFailed {
            element_count,
            element_size: size_of::<T>(),
            source: Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err(),
        }
    }

    #[test]
    fn checks_all_layouts_before_reserving_either_buffer() {
        let oversized_factors = (isize::MAX as usize) / size_of::<f64>() + 1;
        for (count, dimension, expected_count) in [
            (oversized_factors, usize::MAX, oversized_factors),
            (0, usize::MAX, usize::MAX),
        ] {
            let error = allocate_factors_using(
                count,
                dimension,
                |_| panic!("factor reservation before layout validation"),
                |_| panic!("permutation reservation before layout validation"),
            )
            .unwrap_err();
            assert!(
                matches!(error, AllocationError::BufferTooLarge { element_count, .. } if element_count == expected_count)
            );
        }
    }

    #[test]
    fn factor_and_permutation_reservations_follow_order_and_retain_errors() {
        let order = RefCell::new(Vec::new());
        let error = allocate_factors_using(
            4,
            2,
            |count| {
                order.borrow_mut().push("factors");
                assert_eq!(count, 4);
                Err(reservation_error::<f64>(count))
            },
            |_| panic!("must stop after failed factor reservation"),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            AllocationError::ReservationFailed {
                element_count: 4,
                element_size: 8,
                ..
            }
        ));
        assert!(error.source().is_some());
        assert_eq!(*order.borrow(), ["factors"]);

        order.borrow_mut().clear();
        let error = allocate_factors_using(
            4,
            2,
            |count| {
                order.borrow_mut().push("factors");
                buffer::with_capacity(count)
            },
            |count| {
                order.borrow_mut().push("permutation");
                assert_eq!(count, 2);
                Err(reservation_error::<usize>(count))
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, AllocationError::ReservationFailed { element_count: 2, element_size, .. } if element_size == size_of::<usize>())
        );
        assert!(error.source().is_some());
        assert_eq!(*order.borrow(), ["factors", "permutation"]);
    }

    #[test]
    fn reserves_capacity_without_initializing_elements() {
        let (factors, permutation) =
            allocate_factors_using(4, 2, buffer::with_capacity, buffer::with_capacity).unwrap();
        assert!(factors.is_empty());
        assert!(permutation.is_empty());
        assert!(factors.capacity() >= 4);
        assert!(permutation.capacity() >= 2);
        let (factors, permutation) =
            allocate_factors_using(0, 0, buffer::with_capacity, buffer::with_capacity).unwrap();
        assert_eq!((factors.capacity(), permutation.capacity()), (0, 0));
    }

    #[test]
    fn shape_and_finite_checks_precede_allocating() {
        let rectangular = Matrix::from_vec(1, 2, vec![f64::NAN, 1.0]).unwrap();
        assert!(matches!(
            factorize::<false>(&rectangular, |_, _| panic!(
                "allocation for nonsquare input"
            )),
            Err(LuError::NotSquare { rows: 1, cols: 2 })
        ));
        let nonfinite = Matrix::from_vec(2, 2, vec![0.0, 0.0, f64::INFINITY, 0.0]).unwrap();
        assert!(matches!(
            factorize::<true>(&nonfinite, |_, _| panic!("allocation before finite scan")),
            Err(LuError::NonFiniteInput { row: 1, col: 0, .. })
        ));
    }

    #[test]
    fn allocation_failure_precedes_zero_pivot_and_preserves_input() {
        let matrix = Matrix::from_vec(2, 2, vec![0.0; 4]).unwrap();
        let error = factorize::<false>(&matrix, |count, dimension| {
            assert_eq!((count, dimension), (4, 2));
            Err(reservation_error::<usize>(dimension))
        })
        .unwrap_err();
        assert!(matches!(error, LuError::Allocation { .. }));
        let source = error.source().unwrap();
        assert!(source.downcast_ref::<AllocationError>().is_some());
        assert!(
            source
                .source()
                .unwrap()
                .downcast_ref::<std::collections::TryReserveError>()
                .is_some()
        );
        assert_eq!(matrix, Matrix::from_vec(2, 2, vec![0.0; 4]).unwrap());
    }

    #[test]
    fn packed_factors_include_previous_multipliers_after_later_swap() {
        let matrix =
            Matrix::from_vec(3, 3, vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 4.0, 0.0, 2.0]).unwrap();
        let lu = matrix.lu().unwrap();
        assert_eq!(lu.permutation, [2, 0, 1]);
        assert_eq!(lu.factors, [4.0, 0.0, 2.0, 0.0, 2.0, 1.0, 0.25, 0.5, -1.0]);
    }

    #[test]
    fn state_transition_reuses_allocations_on_success_and_failure() {
        for diagonal in [2.0, -0.0] {
            let original = Lu::<AnyPivots> {
                factors: vec![1.0, 3.0, 0.5, diagonal],
                permutation: vec![1, 0],
                state: PhantomData,
            };
            let factor_address = original.factors.as_ptr();
            let permutation_address = original.permutation.as_ptr();
            let factor_capacity = original.factors.capacity();
            let permutation_capacity = original.permutation.capacity();
            if diagonal != 0.0 {
                let strict = original.into_nonzero_pivots().unwrap();
                assert_eq!(strict.factors.as_ptr(), factor_address);
                assert_eq!(strict.permutation.as_ptr(), permutation_address);
                assert_eq!(
                    (strict.factors.capacity(), strict.permutation.capacity()),
                    (factor_capacity, permutation_capacity)
                );
            } else {
                let error = original.into_nonzero_pivots().unwrap_err();
                assert!(matches!(
                    error,
                    LuConversionError::ZeroPivot { index: 1, .. }
                ));
                assert!(error.source().is_none());
                let general = error.into_lu();
                assert_eq!(general.factors.as_ptr(), factor_address);
                assert_eq!(general.permutation.as_ptr(), permutation_address);
                assert_eq!(
                    (general.factors.capacity(), general.permutation.capacity()),
                    (factor_capacity, permutation_capacity)
                );
                assert_eq!(general.factors[3].to_bits(), (-0.0_f64).to_bits());
            }
        }
    }

    #[test]
    fn subtraction_failure_has_the_current_working_coordinates() {
        let matrix = Matrix::from_vec(2, 2, vec![1.0, f64::MAX, -1.0, f64::MAX]).unwrap();
        assert!(
            matches!(matrix.lu(), Err(LuError::NonFiniteComputation { step: 0, row: 1, col: 1, stage: LuStage::UpdateSubtraction, value }) if value == f64::INFINITY)
        );
    }
    #[test]
    fn extraction_allocation_failure_preserves_factors_and_source_chain() {
        let lu = Matrix::from_vec(2, 2, vec![4.0, 1.0, 1.0, 3.0])
            .unwrap()
            .lu()
            .unwrap();
        let factors = lu.factors.clone();
        let permutation = lu.permutation.clone();
        for lower in [true, false] {
            let error = lu
                .extract(lower, |count| {
                    assert_eq!(count, 4);
                    Err(reservation_error::<f64>(count))
                })
                .unwrap_err();
            assert!(matches!(
                error,
                AllocationError::ReservationFailed {
                    element_count: 4,
                    element_size: 8,
                    ..
                }
            ));
            assert!(
                error
                    .source()
                    .unwrap()
                    .downcast_ref::<std::collections::TryReserveError>()
                    .is_some()
            );
            assert_eq!(lu.factors, factors);
            assert_eq!(lu.permutation, permutation);
        }
    }
}
