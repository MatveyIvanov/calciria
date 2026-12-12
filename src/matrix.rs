use std::ops::{Index, IndexMut};

use crate::error::{MatrixAccessError, MatrixConstructionError};
#[cfg(feature = "linalg")]
use crate::{
    ComparisonTolerance, buffer, comparison,
    error::{AllocationError, MatrixComparisonError, MatrixInitializationError},
};

/// An owning matrix with fixed dimensions and zero-based coordinates.
///
/// Elements are supplied row by row, from left to right within each row.
/// Either dimension may be zero. Empty matrices retain both dimensions.
///
/// When `T: PartialEq`, matrices compare equal if their dimensions match
/// and corresponding elements compare equal. For `f64`, all values are
/// allowed, signed zeros compare equal, and NaN compares unequal to itself.
///
/// # Examples
///
/// ```
/// use calciria::Matrix;
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let mut matrix = Matrix::from_vec(2, 3, vec![10, 20, 30, 40, 50, 60])?;
///     assert_eq!((matrix.row_count(), matrix.column_count()), (2, 3));
///     assert_eq!(*matrix.get(1, 0)?, 40);
///     *matrix.get_mut(1, 2)? = 70;
///     assert_eq!(matrix[(1, 2)], 70);
///     matrix[(0, 1)] = 80;
///     assert_eq!(*matrix.get(0, 1)?, 80);
///     Ok(())
/// }
/// ```
///
/// The dimensions are private and stay fixed when elements change.
///
/// ```compile_fail,E0616
/// use calciria::Matrix;
///
/// fn main() {
///     let mut matrix = Matrix::from_vec(1, 1, vec![10]).unwrap();
///     matrix.rows = 2;
/// }
/// ```
///
/// # Panics
///
/// Indexing or assigning through a `(row, col)` tuple panics if either
/// coordinate is out of bounds. Use [`get`](Self::get) or
/// [`get_mut`](Self::get_mut) for checked access.
#[derive(Debug, PartialEq)]
pub struct Matrix<T = f64> {
    rows: usize,
    cols: usize,
    elements: Vec<T>,
}

impl<T> Matrix<T> {
    /// Takes ownership of exactly `rows * cols` elements in row-major order.
    ///
    /// The constructor reuses the input vector's storage without allocating a
    /// new buffer or cloning elements. It validates the number of initialized
    /// elements using `data.len()`. A zero dimension requires empty input.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixConstructionError::SizeOverflow`] when the dimension
    /// product exceeds `usize::MAX`, before checking the element count.
    /// Returns [`MatrixConstructionError::ElementCountMismatch`] when the
    /// dimension product fits but differs from the input length.
    /// On either error, the input vector and its elements are dropped.
    ///
    /// # Examples
    ///
    /// Read any information needed from the vector before passing it in.
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let data = vec![10];
    ///     let count = data.len();
    ///     assert!(Matrix::from_vec(2, 1, data).is_err());
    ///     assert_eq!(count, 1);
    /// }
    /// ```
    ///
    /// The call moves the vector even when the shape is invalid.
    ///
    /// ```compile_fail,E0382
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let data = vec![10];
    ///     assert!(Matrix::from_vec(2, 1, data).is_err());
    ///     assert_eq!(data.len(), 1);
    /// }
    /// ```
    pub fn from_vec(
        rows: usize,
        cols: usize,
        data: Vec<T>,
    ) -> Result<Self, MatrixConstructionError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(MatrixConstructionError::SizeOverflow { rows, cols })?;
        let actual = data.len();
        if expected != actual {
            return Err(MatrixConstructionError::ElementCountMismatch {
                rows,
                cols,
                expected,
                actual,
            });
        }

        Ok(Self {
            rows,
            cols,
            elements: data,
        })
    }

    /// Returns the number of rows supplied at construction.
    pub fn row_count(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns supplied at construction.
    pub fn column_count(&self) -> usize {
        self.cols
    }

    /// Returns whether the matrix has zero elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Borrows the element at the given zero-based row and column.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixAccessError::OutOfBounds`] if either coordinate is
    /// greater than or equal to its dimension.
    ///
    /// # Examples
    ///
    /// Use the reference while the matrix is still in scope.
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let matrix = Matrix::from_vec(1, 1, vec![10]).unwrap();
    ///     let element = matrix.get(0, 0).unwrap();
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    ///
    /// The element reference cannot outlive the matrix.
    ///
    /// ```compile_fail,E0597
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let element = {
    ///         let matrix = Matrix::from_vec(1, 1, vec![10]).unwrap();
    ///         matrix.get(0, 0).unwrap()
    ///     };
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    pub fn get(&self, row: usize, col: usize) -> Result<&T, MatrixAccessError> {
        Ok(&self.elements[self.offset(row, col)?])
    }

    /// Mutably borrows the element at the given zero-based row and column.
    ///
    /// The borrow permits changing or replacing that element while preserving
    /// both dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixAccessError::OutOfBounds`] if either coordinate is
    /// greater than or equal to its dimension. An invalid coordinate leaves
    /// all elements intact.
    ///
    /// # Examples
    ///
    /// Use each reference before taking the next mutable borrow.
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let mut matrix = Matrix::from_vec(1, 2, vec![10, 20]).unwrap();
    ///     let element = matrix.get(0, 0).unwrap();
    ///     assert_eq!(*element, 10);
    ///     let first = matrix.get_mut(0, 0).unwrap();
    ///     *first = 30;
    ///     *matrix.get_mut(0, 1).unwrap() = 40;
    /// }
    /// ```
    ///
    /// A shared reference cannot be used after taking a mutable borrow.
    ///
    /// ```compile_fail,E0502
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let mut matrix = Matrix::from_vec(1, 2, vec![10, 20]).unwrap();
    ///     let element = matrix.get(0, 0).unwrap();
    ///     *matrix.get_mut(0, 1).unwrap() = 40;
    ///     assert_eq!(*element, 10);
    /// }
    /// ```
    ///
    /// Mutable borrows of different coordinates cannot overlap.
    ///
    /// ```compile_fail,E0499
    /// use calciria::Matrix;
    ///
    /// fn main() {
    ///     let mut matrix = Matrix::from_vec(1, 2, vec![10, 20]).unwrap();
    ///     let first = matrix.get_mut(0, 0).unwrap();
    ///     let second = matrix.get_mut(0, 1).unwrap();
    ///     *first = 30;
    ///     *second = 40;
    /// }
    /// ```
    pub fn get_mut(&mut self, row: usize, col: usize) -> Result<&mut T, MatrixAccessError> {
        let offset = self.offset(row, col)?;
        Ok(&mut self.elements[offset])
    }

    fn offset(&self, row: usize, col: usize) -> Result<usize, MatrixAccessError> {
        if row >= self.rows || col >= self.cols {
            return Err(MatrixAccessError::OutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }

        // Valid coordinates give an offset below rows * cols, which the
        // constructor checked is representable and equals the buffer length.
        Ok(row * self.cols + col)
    }
}

#[cfg(feature = "linalg")]
impl Matrix<f64> {
    /// Compares corresponding elements using explicit absolute and relative tolerances.
    ///
    /// Requires `linalg`. Every pair must satisfy the scalar rules documented on
    /// [`ComparisonTolerance`]. NaN is never close; infinities are close only when
    /// equal. Equal-shaped empty containers are close. Exact `PartialEq` is unchanged.
    ///
    /// Borrows both inputs without changing or allocating storage. Takes O(rows * cols)
    /// time in the worst case and O(1) extra space, stopping at the first pair
    /// that is not close. Approximate equality is symmetric but is not transitive.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixComparisonError::ShapeMismatch`] if dimensions differ, before examining elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{ComparisonTolerance, Matrix};
    ///
    /// let left = Matrix::from_vec(1, 2, vec![1.0, 2.0])?;
    /// let right = Matrix::from_vec(1, 2, vec![1.001, 2.002])?;
    /// let tolerance = ComparisonTolerance::new(0.0, 0.01)?;
    /// assert!(left.approx_eq(&right, tolerance)?);
    /// assert_ne!(left, right);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Approximate comparison is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{ComparisonTolerance, Matrix};
    /// let tolerance = ComparisonTolerance::new(0.0, 0.01).unwrap();
    /// let value = Matrix::from_vec(1, 1, vec![1_i32]).unwrap();
    /// let result = value.approx_eq(&value, tolerance);
    /// ```
    pub fn approx_eq(
        &self,
        other: &Self,
        tolerance: ComparisonTolerance,
    ) -> Result<bool, MatrixComparisonError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixComparisonError::ShapeMismatch {
                left_rows: self.rows,
                left_cols: self.cols,
                right_rows: other.rows,
                right_cols: other.cols,
            });
        }
        Ok(self
            .elements
            .iter()
            .zip(&other.elements)
            .all(|(&left, &right)| comparison::scalar_eq(left, right, tolerance)))
    }

    /// Creates a `rows` by `cols` matrix of positive zeros (`0.0`).
    ///
    /// Requires `linalg`. Initialization takes O(rows * cols) time and element
    /// storage. A zero dimension preserves both dimensions, takes constant time,
    /// and needs no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixInitializationError::SizeOverflow`](crate::error::MatrixInitializationError::SizeOverflow)
    /// if `rows * cols` exceeds `usize::MAX`, before checking the buffer layout.
    /// Returns [`MatrixInitializationError::Allocation`](crate::error::MatrixInitializationError::Allocation)
    /// if the layout is too large or fallible reservation reports a failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let matrix = Matrix::zeros(2, 3)?;
    /// assert_eq!((matrix.row_count(), matrix.column_count()), (2, 3));
    /// assert_eq!(matrix[(1, 2)], 0.0);
    /// # Ok::<(), calciria::error::MatrixInitializationError>(())
    /// ```
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, MatrixInitializationError> {
        let count = rows
            .checked_mul(cols)
            .ok_or(MatrixInitializationError::SizeOverflow { rows, cols })?;
        let mut elements = buffer::try_with_capacity(count)?;
        elements.resize(count, 0.0);
        Ok(Self {
            rows,
            cols,
            elements,
        })
    }

    /// Creates a square identity matrix with `size` rows and columns.
    ///
    /// Requires `linalg`. Diagonal entries are exactly `1.0`; all other entries
    /// are positive zero. Initialization takes O(size squared) time and element
    /// storage. Size zero creates a `0 x 0` matrix without element storage.
    ///
    /// # Errors
    ///
    /// Uses the shape and allocation checks of [`zeros`](Self::zeros), in the
    /// same order, with both dimensions equal to `size`.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let identity = Matrix::identity(2)?;
    /// assert_eq!(identity[(0, 0)], 1.0);
    /// assert_eq!(identity[(0, 1)], 0.0);
    /// assert_eq!(identity[(1, 1)], 1.0);
    /// # Ok::<(), calciria::error::MatrixInitializationError>(())
    /// ```
    pub fn identity(size: usize) -> Result<Self, MatrixInitializationError> {
        let mut matrix = Self::zeros(size, size)?;
        for index in 0..size {
            matrix[(index, index)] = 1.0;
        }
        Ok(matrix)
    }

    /// Copies the transpose into a new owned matrix, preserving `self`.
    ///
    /// Requires `linalg`. The result has `self.column_count()` rows and
    /// `self.row_count()` columns, with `result[(col, row)] = self[(row, col)]`.
    /// No arithmetic is performed: finite values, signed zeros, infinities,
    /// and NaNs are preserved. The result can outlive the source and be changed
    /// independently. The source remains unchanged on success and error.
    ///
    /// Takes O(rows * cols) time and new element storage. Empty matrices take
    /// constant time, swap dimensions, and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`](crate::error::AllocationError) if creating
    /// the result buffer fails under the fallible allocation contract.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let output = {
    ///     let source = Matrix::from_vec(1, 2, vec![3.0, 7.0])?;
    ///     source.transpose()?
    /// };
    /// assert_eq!((output.row_count(), output.column_count()), (2, 1));
    /// assert_eq!(output[(1, 0)], 7.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Transpose is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    ///
    /// let matrix = Matrix::from_vec(1, 2, vec![3_i32, 7]).unwrap();
    /// let output = matrix.transpose();
    /// ```
    pub fn transpose(&self) -> Result<Self, AllocationError> {
        let mut elements = buffer::try_with_capacity(self.elements.len())?;
        // An empty matrix can have a nonzero dimension as large as usize::MAX.
        if !self.is_empty() {
            for col in 0..self.cols {
                elements.extend(self.elements.chunks_exact(self.cols).map(|row| row[col]));
            }
        }
        Ok(Self {
            rows: self.cols,
            cols: self.rows,
            elements,
        })
    }
}

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    /// Borrows the element at the given zero-based `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either coordinate is greater than or equal to its dimension.
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.get(row, col).unwrap()
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    /// Mutably borrows the element at the given zero-based `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if either coordinate is greater than or equal to its dimension.
    /// A failed bounds check preserves all elements.
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        self.get_mut(row, col).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::ptr;

    use super::{Matrix, MatrixAccessError, MatrixConstructionError};

    fn rectangular_matrix() -> Matrix<i32> {
        Matrix {
            rows: 2,
            cols: 3,
            elements: vec![10, 20, 30, 40, 50, 60],
        }
    }

    #[test]
    fn construction_reuses_storage_and_preserves_input_order() {
        let mut data = Vec::with_capacity(8);
        data.extend([10, 20, 30, 40, 50, 60]);
        let original_start = data.as_ptr();

        let matrix = Matrix::from_vec(2, 3, data).unwrap();
        assert!(ptr::eq(original_start, matrix.elements.as_ptr()));
        assert_eq!(matrix, rectangular_matrix());
        assert_eq!((matrix.row_count(), matrix.column_count()), (2, 3));
        assert!(!matrix.is_empty());
    }

    #[test]
    fn construction_reports_short_and_long_inputs() {
        for actual in [4, 7] {
            let mut data = Vec::with_capacity(8);
            data.resize(actual, 0);
            assert!(matches!(
                Matrix::from_vec(2, 3, data),
                Err(MatrixConstructionError::ElementCountMismatch {
                    rows: 2,
                    cols: 3,
                    expected: 6,
                    actual: supplied,
                }) if supplied == actual
            ));
        }

        assert!(matches!(
            Matrix::from_vec(3, 0, vec![1]),
            Err(MatrixConstructionError::ElementCountMismatch {
                rows: 3,
                cols: 0,
                expected: 0,
                actual: 1,
            })
        ));
    }

    #[test]
    fn overflowing_product_precedes_count_mismatch_even_for_zero_sized_elements() {
        assert!(matches!(
            Matrix::from_vec(usize::MAX, 2, vec![()]),
            Err(MatrixConstructionError::SizeOverflow {
                rows: usize::MAX,
                cols: 2,
            })
        ));
        assert!(matches!(
            Matrix::<f64>::from_vec(usize::MAX, 1, vec![]),
            Err(MatrixConstructionError::ElementCountMismatch {
                rows: usize::MAX,
                cols: 1,
                expected: usize::MAX,
                actual: 0,
            })
        ));
    }

    #[test]
    fn failed_construction_drops_the_owned_elements() {
        struct CountedDrop<'a>(&'a Cell<usize>);

        impl Drop for CountedDrop<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }

        for (rows, cols) in [(2, 2), (usize::MAX, 2)] {
            let drops = Cell::new(0);
            let result =
                Matrix::from_vec(rows, cols, vec![CountedDrop(&drops), CountedDrop(&drops)]);
            assert!(result.is_err());
            assert_eq!(drops.get(), 2);
        }
    }

    #[test]
    fn empty_matrices_retain_their_shape_and_reject_access() {
        for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let mut matrix = Matrix::<f64>::from_vec(rows, cols, vec![]).unwrap();
            assert_eq!((matrix.row_count(), matrix.column_count()), (rows, cols));
            assert!(matrix.is_empty());
            assert!(matches!(
                matrix.get(0, 0),
                Err(MatrixAccessError::OutOfBounds {
                    row: 0,
                    col: 0,
                    rows: error_rows,
                    cols: error_cols,
                }) if (error_rows, error_cols) == (rows, cols)
            ));
            assert!(matches!(
                matrix.get_mut(0, 0),
                Err(MatrixAccessError::OutOfBounds {
                    row: 0,
                    col: 0,
                    rows: error_rows,
                    cols: error_cols,
                }) if (error_rows, error_cols) == (rows, cols)
            ));
        }
    }

    #[test]
    fn checked_access_maps_rectangular_coordinates() {
        let mut matrix = rectangular_matrix();
        assert_eq!(*matrix.get(0, 0).unwrap(), 10);
        assert_eq!(*matrix.get(1, 0).unwrap(), 40);
        assert_eq!(*matrix.get(1, 2).unwrap(), 60);

        *matrix.get_mut(0, 2).unwrap() = 70;
        assert_eq!(matrix.elements, [10, 20, 70, 40, 50, 60]);
        assert_eq!((matrix.row_count(), matrix.column_count()), (2, 3));
    }

    #[test]
    fn checked_access_rejects_each_invalid_axis_before_mapping_coordinates() {
        let mut matrix = rectangular_matrix();
        for (row, col) in [(2, 0), (0, 3), (2, 3), (usize::MAX, usize::MAX)] {
            for error in [
                matrix.get(row, col).unwrap_err(),
                matrix.get_mut(row, col).unwrap_err(),
            ] {
                let MatrixAccessError::OutOfBounds {
                    row: error_row,
                    col: error_col,
                    rows,
                    cols,
                } = error;
                assert_eq!((error_row, error_col, rows, cols), (row, col, 2, 3));
            }
        }
        assert_eq!(matrix, rectangular_matrix());
    }

    #[test]
    fn zero_sized_elements_keep_their_logical_indices() {
        let mut matrix = Matrix::from_vec(2, 3, vec![(); 6]).unwrap();
        assert!(matrix.get(1, 2).is_ok());
        assert!(matrix.get_mut(1, 2).is_ok());
        assert!(matrix.get(0, 3).is_err());
    }

    #[test]
    fn checked_access_borrows_and_replaces_nonclone_elements() {
        struct Entry(&'static str);

        let mut matrix = Matrix::from_vec(1, 2, vec![Entry("first"), Entry("last")]).unwrap();
        assert_eq!(matrix.get(0, 0).unwrap().0, "first");
        *matrix.get_mut(0, 1).unwrap() = Entry("updated");
        assert_eq!(matrix.get(0, 1).unwrap().0, "updated");
    }

    #[test]
    fn indexing_uses_row_major_order_and_panics_out_of_bounds() {
        let mut matrix = rectangular_matrix();
        assert_eq!(matrix[(1, 0)], 40);

        matrix[(1, 1)] = 80;
        assert_eq!(matrix.elements, [10, 20, 30, 40, 80, 60]);

        for coords in [(2, 0), (0, 3), (usize::MAX, usize::MAX)] {
            assert!(catch_unwind(|| matrix[coords]).is_err());
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    matrix[coords] = 90;
                }))
                .is_err()
            );
            assert_eq!(matrix.elements, [10, 20, 30, 40, 80, 60]);
        }
    }

    #[test]
    fn equality_uses_both_dimensions_and_the_element_order() {
        let first = rectangular_matrix();
        assert_eq!(first, rectangular_matrix());
        assert_ne!(
            first,
            Matrix::from_vec(3, 2, first.elements.clone()).unwrap()
        );
        assert_ne!(
            first,
            Matrix::from_vec(2, 3, vec![10, 30, 20, 40, 50, 60]).unwrap()
        );

        let empty = Matrix::<()>::from_vec(0, 0, vec![]).unwrap();
        let zero_rows = Matrix::<()>::from_vec(0, 3, vec![]).unwrap();
        let zero_cols = Matrix::<()>::from_vec(3, 0, vec![]).unwrap();
        assert_ne!(empty, zero_rows);
        assert_ne!(empty, zero_cols);
        assert_ne!(zero_rows, zero_cols);
    }

    #[test]
    fn floating_point_equality_follows_f64() {
        let positive = Matrix::from_vec(1, 2, vec![0.0, f64::INFINITY]).unwrap();
        let negative = Matrix::from_vec(1, 2, vec![-0.0, f64::INFINITY]).unwrap();
        let nan = Matrix::from_vec(1, 1, vec![f64::NAN]).unwrap();

        assert_eq!(positive, negative);
        assert_ne!(nan, nan);
    }
}

#[cfg(all(test, feature = "linalg"))]
mod numerical_tests {
    use super::Matrix;
    use crate::error::{AllocationError, MatrixInitializationError};

    #[test]
    fn zeros_preserve_rectangular_and_empty_shapes() {
        for (rows, cols) in [
            (2, 3),
            (3, 2),
            (1, 1),
            (0, 0),
            (0, 3),
            (3, 0),
            (0, usize::MAX),
            (usize::MAX, 0),
        ] {
            let matrix = Matrix::zeros(rows, cols).unwrap();
            assert_eq!((matrix.row_count(), matrix.column_count()), (rows, cols));
            assert_eq!(matrix.elements.len(), rows * cols);
            assert!(matrix.elements.iter().all(|value| value.to_bits() == 0));
            if matrix.is_empty() {
                assert_eq!(matrix.elements.capacity(), 0);
            }
        }
    }

    #[test]
    fn zero_matrix_checks_shape_before_buffer_layout() {
        assert!(matches!(
            Matrix::zeros(usize::MAX, 2),
            Err(MatrixInitializationError::SizeOverflow {
                rows: usize::MAX,
                cols: 2
            })
        ));
        let count = (isize::MAX as usize) / size_of::<f64>() + 1;
        assert!(matches!(
            Matrix::zeros(1, count),
            Err(MatrixInitializationError::Allocation {
                source: AllocationError::BufferTooLarge { element_count, element_size }
            }) if element_count == count && element_size == size_of::<f64>()
        ));
    }

    #[test]
    fn identity_has_ones_on_the_diagonal_and_positive_zeros_elsewhere() {
        for size in [0, 1, 4] {
            let matrix = Matrix::identity(size).unwrap();
            assert_eq!((matrix.row_count(), matrix.column_count()), (size, size));
            for row in 0..size {
                for col in 0..size {
                    let expected: f64 = if row == col { 1.0 } else { 0.0 };
                    assert_eq!(matrix[(row, col)].to_bits(), expected.to_bits());
                }
            }
            if size == 0 {
                assert_eq!(matrix.elements.capacity(), 0);
            }
        }
    }

    #[test]
    fn identity_distinguishes_shape_overflow_from_invalid_layout() {
        let overflow_size = 1_usize << (usize::BITS / 2);
        assert!(matches!(
            Matrix::identity(overflow_size),
            Err(MatrixInitializationError::SizeOverflow { rows, cols })
                if rows == overflow_size && cols == overflow_size
        ));
        let layout_size = 1_usize << ((usize::BITS - 4) / 2);
        assert!(matches!(
            Matrix::identity(layout_size),
            Err(MatrixInitializationError::Allocation {
                source: AllocationError::BufferTooLarge { element_count, element_size }
            }) if element_count == layout_size * layout_size && element_size == size_of::<f64>()
        ));
    }

    #[test]
    fn transpose_maps_rectangles_into_independent_storage() {
        let mut source = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mut transposed = source.transpose().unwrap();
        assert_eq!((transposed.row_count(), transposed.column_count()), (3, 2));
        assert_eq!(transposed.elements, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_ne!(source.elements.as_ptr(), transposed.elements.as_ptr());
        transposed[(1, 0)] = 20.0;
        assert_eq!(source.elements, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        source[(0, 2)] = 30.0;
        assert_eq!(transposed[(2, 0)], 3.0);
    }

    #[test]
    fn empty_transpose_swaps_dimensions_without_element_storage() {
        for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let source = Matrix::<f64>::from_vec(rows, cols, vec![]).unwrap();
            let transposed = source.transpose().unwrap();
            assert_eq!(
                (transposed.row_count(), transposed.column_count()),
                (cols, rows)
            );
            assert_eq!(transposed.elements.capacity(), 0);
            assert_eq!(transposed.transpose().unwrap(), source);
        }
    }

    #[test]
    fn double_transpose_restores_square_rectangular_row_and_column_matrices() {
        for (rows, cols) in [(2, 3), (3, 2), (2, 2), (1, 6), (6, 1), (1, 1)] {
            let data = (0..rows * cols).map(|index| index as f64 * 0.125).collect();
            let source = Matrix::from_vec(rows, cols, data).unwrap();
            assert_eq!(source.transpose().unwrap().transpose().unwrap(), source);
        }
    }

    #[test]
    fn transpose_preserves_nonfinite_values_signed_zeros_and_extreme_scales() {
        let values = [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            f64::from_bits(1),
            -9.0,
        ];
        let source = Matrix::from_vec(2, 4, values.to_vec()).unwrap();
        let transposed = source.transpose().unwrap();
        let restored = transposed.transpose().unwrap();
        for row in 0..2 {
            for col in 0..4 {
                let expected = values[row * 4 + col];
                for actual in [
                    source[(row, col)],
                    transposed[(col, row)],
                    restored[(row, col)],
                ] {
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "linalg"))]
mod comparison_tests {
    use super::*;

    #[test]
    fn comparison_checks_dimensions_before_elements() {
        let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
        let left = Matrix::from_vec(1, 2, vec![f64::NAN; 2]).unwrap();
        let right = Matrix::from_vec(2, 1, vec![f64::NAN; 2]).unwrap();
        assert!(matches!(
            left.approx_eq(&right, tolerance),
            Err(MatrixComparisonError::ShapeMismatch {
                left_rows: 1,
                left_cols: 2,
                right_rows: 2,
                right_cols: 1
            })
        ));
    }

    #[test]
    fn comparison_visits_every_pair_and_preserves_inputs() {
        let tolerance = ComparisonTolerance::new(0.125, 0.0).unwrap();
        let left = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut right = Matrix::from_vec(2, 2, vec![1.125, 2.125, 3.125, 4.125]).unwrap();
        assert!(left.approx_eq(&right, tolerance).unwrap());
        right.elements[3] = 9.0;
        assert!(!left.approx_eq(&right, tolerance).unwrap());
        assert_eq!(left.elements, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(right.elements, vec![1.125, 2.125, 3.125, 9.0]);
    }
}
