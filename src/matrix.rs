use std::ops::{Index, IndexMut};

use crate::error::{MatrixAccessError, MatrixConstructionError};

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
