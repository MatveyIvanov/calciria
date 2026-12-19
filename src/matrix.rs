use std::ops::{Index, IndexMut};

use crate::error::{MatrixAccessError, MatrixConstructionError};
#[cfg(feature = "linalg")]
use crate::{
    ComparisonTolerance, DotAccumulation, Vector, buffer, comparison,
    error::{
        AllocationError, MatrixArithmeticError, MatrixComparisonError, MatrixInitializationError,
        MatrixProductError, MatrixVectorProductError,
    },
    reduction,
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
    /// Multiplies this matrix by `other` into a new owned matrix.
    ///
    /// Requires `linalg`. An `m x k` matrix times a `k x n` matrix produces an
    /// `m x n` result. Uses [`matmul_using`](Self::matmul_using) with
    /// [`DotAccumulation::Compensated`]; see that method for the numerical,
    /// allocation, and empty-shape contracts. Both inputs remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixProductError::ShapeMismatch`] for incompatible inner
    /// dimensions, then [`MatrixProductError::SizeOverflow`] if the output
    /// element count overflows, then [`MatrixProductError::Allocation`] if
    /// creating the output buffer fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let left = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    /// let right = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0])?;
    /// assert_eq!(left.matmul(&right)?, Matrix::from_vec(2, 2, vec![58.0, 64.0, 139.0, 154.0])?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Numerical products are available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    /// let matrix = Matrix::from_vec(1, 1, vec![2_i32]).unwrap();
    /// let result = matrix.matmul(&matrix);
    /// ```
    ///
    /// A vector operand uses [`matvec`](Self::matvec).
    ///
    /// ```compile_fail,E0308
    /// use calciria::{Matrix, Vector};
    /// let matrix = Matrix::from_vec(1, 1, vec![2.0_f64]).unwrap();
    /// let vector = Vector::from_vec(vec![3.0_f64]);
    /// let result = matrix.matmul(&vector);
    /// ```
    pub fn matmul(&self, other: &Self) -> Result<Self, MatrixProductError> {
        self.matmul_using(other, DotAccumulation::default())
    }

    /// Multiplies matrices using the selected dot-product accumulation.
    ///
    /// Requires `linalg`. Input shapes `m x k` and `k x n` produce an `m x n`
    /// owned result. Both inputs remain unchanged on success and error.
    /// Each output is the dot product of its left row and right column, with
    /// separately rounded `f64` products and no fused multiply-add.
    ///
    /// [`DotAccumulation::Compensated`] visits the inner index in ascending
    /// order, using Neumaier's main sum and correction. A non-finite product,
    /// main sum, or correction permanently discards the correction; subsequent
    /// products use ordinary left-to-right addition from the current main sum.
    /// Otherwise the final ordinary addition of sum and correction can overflow.
    /// Product rounding and underflow are not repaired, and intermediate overflow
    /// can lose a finite mathematical result. Correct rounding and small relative
    /// error under arbitrary cancellation are not guaranteed.
    ///
    /// [`DotAccumulation::Uncompensated`] uses ordinary additions without a
    /// correction. Grouping is an implementation detail. Without intermediate
    /// overflow or underflow, its absolute error is bounded by
    /// `gamma_k * sum(abs(exact_products))`, where `gamma_k = k*u/(1-k*u)` and
    /// `u = 2^-53`, provided `k*u < 1`.
    ///
    /// All `f64` inputs are accepted. NaN propagates within each output, including
    /// `infinity * 0`; opposite infinite contributions give NaN. Overflow may
    /// produce infinity without an error. Empty inner dimensions produce positive
    /// zeros. NaN payloads, NaN signs, and result bits across platforms are not
    /// guaranteed.
    ///
    /// Takes O(m*n*(k+1)) time and O(m*n) new element storage. Only the output
    /// buffer is allocated; right columns are read directly. Zero-element outputs
    /// retain both dimensions, take constant time, and need no element storage.
    ///
    /// # Errors
    ///
    /// Checks input compatibility first, returning
    /// [`MatrixProductError::ShapeMismatch`] even for empty outputs. Next checks
    /// the output element count, returning [`MatrixProductError::SizeOverflow`]
    /// if `m*n` exceeds `usize::MAX`. Finally validates the output layout and
    /// reserves it fallibly, returning [`MatrixProductError::Allocation`] on
    /// failure. Numerical evaluation starts only after these checks.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{DotAccumulation, Matrix};
    ///
    /// let left = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0])?;
    /// let right = Matrix::from_vec(3, 1, vec![4.0, -5.0, 6.0])?;
    /// for mode in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
    ///     assert_eq!(left.matmul_using(&right, mode)?[(0, 0)], 12.0);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Numerical products are available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{DotAccumulation, Matrix};
    /// let matrix = Matrix::from_vec(1, 1, vec![2_i32]).unwrap();
    /// let result = matrix.matmul_using(&matrix, DotAccumulation::Compensated);
    /// ```
    ///
    /// Norm algorithms cannot select matrix-product accumulation.
    ///
    /// ```compile_fail,E0308
    /// use calciria::{Matrix, NormAlgorithm};
    /// let matrix = Matrix::from_vec(1, 1, vec![2.0_f64]).unwrap();
    /// let result = matrix.matmul_using(&matrix, NormAlgorithm::Scaled);
    /// ```
    pub fn matmul_using(
        &self,
        other: &Self,
        accumulation: DotAccumulation,
    ) -> Result<Self, MatrixProductError> {
        if self.cols != other.rows {
            return Err(MatrixProductError::ShapeMismatch {
                left_rows: self.rows,
                left_cols: self.cols,
                right_rows: other.rows,
                right_cols: other.cols,
            });
        }
        let count = self
            .rows
            .checked_mul(other.cols)
            .ok_or(MatrixProductError::SizeOverflow {
                rows: self.rows,
                cols: other.cols,
            })?;
        let mut elements = buffer::with_capacity(count)?;
        if self.cols == 0 {
            elements.resize(count, 0.0);
        } else if count != 0 {
            match accumulation {
                DotAccumulation::Compensated => {
                    for row in self.elements.chunks_exact(self.cols) {
                        for col in 0..other.cols {
                            elements.push(reduction::compensated_dot(row, |inner| {
                                other.elements[inner * other.cols + col]
                            }));
                        }
                    }
                }
                DotAccumulation::Uncompensated => {
                    for row in self.elements.chunks_exact(self.cols) {
                        for col in 0..other.cols {
                            elements.push(reduction::uncompensated_dot(row, |inner| {
                                other.elements[inner * other.cols + col]
                            }));
                        }
                    }
                }
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: other.cols,
            elements,
        })
    }

    /// Multiplies this matrix by a vector into a new owned vector.
    ///
    /// Requires `linalg`. An `m x k` matrix times a length-`k` vector produces a
    /// length-`m` result. Uses [`matvec_using`](Self::matvec_using) with
    /// [`DotAccumulation::Compensated`]; see that method for the numerical,
    /// allocation, and empty-shape contracts. Both inputs remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixVectorProductError::ShapeMismatch`] for incompatible
    /// dimensions before attempting to allocate. Output allocation failures return
    /// [`MatrixVectorProductError::Allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{Matrix, Vector};
    ///
    /// let matrix = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    /// let vector = Vector::from_vec(vec![2.0, -1.0, 3.0]);
    /// assert_eq!(matrix.matvec(&vector)?, Vector::from_vec(vec![9.0, 21.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Numerical products are available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{Matrix, Vector};
    /// let matrix = Matrix::from_vec(1, 1, vec![2_i32]).unwrap();
    /// let vector = Vector::from_vec(vec![3_i32]);
    /// let result = matrix.matvec(&vector);
    /// ```
    ///
    /// A matrix operand uses [`matmul`](Self::matmul).
    ///
    /// ```compile_fail,E0308
    /// use calciria::Matrix;
    /// let matrix = Matrix::from_vec(1, 1, vec![2.0_f64]).unwrap();
    /// let result = matrix.matvec(&matrix);
    /// ```
    pub fn matvec(&self, other: &Vector<f64>) -> Result<Vector<f64>, MatrixVectorProductError> {
        self.matvec_using(other, DotAccumulation::default())
    }

    /// Multiplies a matrix by a vector using the selected accumulation.
    ///
    /// Requires `linalg`. An `m x k` matrix and length-`k` vector produce a new
    /// length-`m` vector. Each output is its matrix row's dot product with the
    /// vector. Uses the same separately rounded products, compensation, fallback,
    /// uncompensated error bound, and special-value behavior as
    /// [`matmul_using`](Self::matmul_using), with the same inner dimension `k`.
    ///
    /// Inputs remain unchanged on success and error. Takes O(m*(k+1)) time and
    /// O(m) new element storage, allocating only the output. Zero output length
    /// takes constant time without visiting inputs or allocating element storage.
    /// An empty inner dimension produces `m` positive zeros.
    ///
    /// # Errors
    ///
    /// Checks the matrix column count against the vector length first, returning
    /// [`MatrixVectorProductError::ShapeMismatch`] on mismatch, even with no
    /// output rows. Then validates and reserves the output buffer fallibly;
    /// failures return [`MatrixVectorProductError::Allocation`]. Numerical
    /// evaluation starts only after these checks.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::{DotAccumulation, Matrix, Vector};
    ///
    /// let matrix = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
    /// let vector = Vector::from_vec(vec![5.0, -1.0]);
    /// for mode in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
    ///     assert_eq!(matrix.matvec_using(&vector, mode)?, Vector::from_vec(vec![3.0, 11.0]));
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Numerical products are available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::{DotAccumulation, Matrix, Vector};
    /// let matrix = Matrix::from_vec(1, 1, vec![2_i32]).unwrap();
    /// let vector = Vector::from_vec(vec![3_i32]);
    /// let result = matrix.matvec_using(&vector, DotAccumulation::Compensated);
    /// ```
    ///
    /// Norm algorithms cannot select matrix-vector accumulation.
    ///
    /// ```compile_fail,E0308
    /// use calciria::{Matrix, NormAlgorithm, Vector};
    /// let matrix = Matrix::from_vec(1, 1, vec![2.0_f64]).unwrap();
    /// let vector = Vector::from_vec(vec![3.0_f64]);
    /// let result = matrix.matvec_using(&vector, NormAlgorithm::Scaled);
    /// ```
    pub fn matvec_using(
        &self,
        other: &Vector<f64>,
        accumulation: DotAccumulation,
    ) -> Result<Vector<f64>, MatrixVectorProductError> {
        if self.cols != other.len() {
            return Err(MatrixVectorProductError::ShapeMismatch {
                matrix_rows: self.rows,
                matrix_cols: self.cols,
                vector_len: other.len(),
            });
        }
        let mut elements = buffer::with_capacity(self.rows)?;
        if self.cols == 0 {
            elements.resize(self.rows, 0.0);
        } else {
            let right = other.as_slice();
            match accumulation {
                DotAccumulation::Compensated => {
                    elements.extend(
                        self.elements
                            .chunks_exact(self.cols)
                            .map(|row| reduction::compensated_dot(row, |inner| right[inner])),
                    );
                }
                DotAccumulation::Uncompensated => {
                    elements.extend(
                        self.elements
                            .chunks_exact(self.cols)
                            .map(|row| reduction::uncompensated_dot(row, |inner| right[inner])),
                    );
                }
            }
        }
        Ok(Vector::from_vec(elements))
    }

    /// Adds corresponding elements into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input dimensions. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(rows * cols) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixArithmeticError::ShapeMismatch`] when input dimensions differ,
    /// before allocating output storage. Allocation failures return
    /// [`MatrixArithmeticError::Allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let left = Matrix::from_vec(1, 2, vec![1.0, 3.0])?;
    /// let right = Matrix::from_vec(1, 2, vec![2.0, 1.0])?;
    /// let output = left.add(&right)?;
    /// assert_eq!(output, Matrix::from_vec(1, 2, vec![3.0, 4.0])?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    /// let value = Matrix::from_vec(1, 1, vec![1_i32]).unwrap();
    /// let output = value.add(&value);
    /// ```
    pub fn add(&self, other: &Self) -> Result<Self, MatrixArithmeticError> {
        self.zip_map(other, |left, right| left + right)
    }

    /// Subtracts corresponding elements of `other` from `self` into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input dimensions. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(rows * cols) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixArithmeticError::ShapeMismatch`] when input dimensions differ,
    /// before allocating output storage. Allocation failures return
    /// [`MatrixArithmeticError::Allocation`].
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let left = Matrix::from_vec(1, 2, vec![1.0, 3.0])?;
    /// let right = Matrix::from_vec(1, 2, vec![2.0, 1.0])?;
    /// let output = left.sub(&right)?;
    /// assert_eq!(output, Matrix::from_vec(1, 2, vec![-1.0, 2.0])?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    /// let value = Matrix::from_vec(1, 1, vec![1_i32]).unwrap();
    /// let output = value.sub(&value);
    /// ```
    pub fn sub(&self, other: &Self) -> Result<Self, MatrixArithmeticError> {
        self.zip_map(other, |left, right| left - right)
    }

    /// Multiplies every element by `scalar` into a new owned result.
    ///
    /// Requires `linalg`. The result retains the input dimensions. Inputs remain
    /// unchanged on success and error. Each output uses ordinary `f64` arithmetic:
    /// NaN and infinity are accepted, overflow may produce infinity, and signed
    /// zeros follow the scalar operation. NaN payloads and signs are not guaranteed.
    ///
    /// Takes O(rows * cols) time and new element storage. Empty results take
    /// constant time and need no element-storage allocation.
    ///
    /// # Errors
    ///
    /// Returns [`AllocationError`] if creating the result buffer fails under
    /// the fallible allocation contract.
    ///
    /// # Examples
    ///
    /// ```
    /// use calciria::Matrix;
    ///
    /// let left = Matrix::from_vec(1, 2, vec![1.0, 3.0])?;
    /// let output = left.scale(2.0)?;
    /// assert_eq!(output, Matrix::from_vec(1, 2, vec![2.0, 6.0])?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// This operation is available only for `f64`.
    ///
    /// ```compile_fail,E0599
    /// use calciria::Matrix;
    /// let value = Matrix::from_vec(1, 1, vec![1_i32]).unwrap();
    /// let output = value.scale(2.0);
    /// ```
    pub fn scale(&self, scalar: f64) -> Result<Self, AllocationError> {
        let mut elements = buffer::with_capacity(self.elements.len())?;
        elements.extend(self.elements.iter().map(|&value| value * scalar));
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            elements,
        })
    }

    fn zip_map(
        &self,
        other: &Self,
        operation: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, MatrixArithmeticError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(MatrixArithmeticError::ShapeMismatch {
                left_rows: self.rows,
                left_cols: self.cols,
                right_rows: other.rows,
                right_cols: other.cols,
            });
        }
        let mut elements = buffer::with_capacity(self.elements.len())?;
        elements.extend(
            self.elements
                .iter()
                .zip(&other.elements)
                .map(|(&left, &right)| operation(left, right)),
        );
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            elements,
        })
    }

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
        let mut elements = buffer::with_capacity(count)?;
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
        let mut elements = buffer::with_capacity(self.elements.len())?;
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

#[cfg(all(test, feature = "linalg"))]
mod arithmetic_tests {
    use super::*;

    fn values(elements: Vec<f64>) -> Matrix {
        Matrix::from_vec(2, 3, elements).unwrap()
    }

    fn assert_elements(actual: &Matrix, expected: &[f64]) {
        assert_eq!(actual.elements.len(), expected.len());
        for (index, (&actual, &expected)) in actual.elements.iter().zip(expected).enumerate() {
            if expected.is_nan() {
                assert!(actual.is_nan(), "element {index}");
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
            }
        }
    }

    #[test]
    fn arithmetic_maps_each_coordinate_and_preserves_owned_inputs() {
        let left = values(vec![-2.0, 3.0, 4.0, 0.0, 1.5, -0.5]);
        let right = values(vec![5.0, 4.0, -4.0, -1.0, 0.5, 2.0]);
        let mut sum = left.add(&right).unwrap();
        let difference = left.sub(&right).unwrap();
        let scaled = left.scale(2.0).unwrap();
        assert_elements(&sum, &[3.0, 7.0, 0.0, -1.0, 2.0, 1.5]);
        assert_elements(&difference, &[-7.0, -1.0, 8.0, 1.0, 1.0, -2.5]);
        assert_elements(&scaled, &[-4.0, 6.0, 8.0, 0.0, 3.0, -1.0]);
        for output in [&sum, &difference, &scaled] {
            assert_eq!((output.rows, output.cols), (2, 3));
        }
        sum.elements[0] = 99.0;
        assert_elements(&left, &[-2.0, 3.0, 4.0, 0.0, 1.5, -0.5]);
        assert_elements(&right, &[5.0, 4.0, -4.0, -1.0, 0.5, 2.0]);
        drop(left);
        drop(right);
        assert_eq!(sum.elements[0], 99.0);
        assert_elements(&difference, &[-7.0, -1.0, 8.0, 1.0, 1.0, -2.5]);
    }

    #[test]
    fn add_preserves_scalar_special_value_behavior() {
        let left = values(vec![-0.0, 0.0, f64::INFINITY, f64::MAX, f64::NAN, 1.0]);
        let right = values(vec![-0.0, -0.0, f64::NEG_INFINITY, f64::MAX, 1.0, -1.0]);
        assert_elements(
            &left.add(&right).unwrap(),
            &[-0.0, 0.0, f64::NAN, f64::INFINITY, f64::NAN, 0.0],
        );
    }

    #[test]
    fn sub_preserves_scalar_special_value_behavior() {
        let left = values(vec![-0.0, 0.0, f64::INFINITY, -f64::MAX, f64::NAN, 1.0]);
        let right = values(vec![0.0, -0.0, f64::INFINITY, f64::MAX, 1.0, 1.0]);
        assert_elements(
            &left.sub(&right).unwrap(),
            &[-0.0, 0.0, f64::NAN, f64::NEG_INFINITY, f64::NAN, 0.0],
        );
    }

    #[test]
    fn scale_evaluates_zero_and_nonfinite_scalars_without_shortcuts() {
        let source = values(vec![
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MAX,
        ]);
        assert_elements(
            &source.scale(-0.0).unwrap(),
            &[0.0, -0.0, f64::NAN, f64::NAN, f64::NAN, -0.0],
        );
        assert_elements(&source.scale(f64::NAN).unwrap(), &[f64::NAN; 6]);
        assert_elements(
            &source.scale(f64::INFINITY).unwrap(),
            &[
                f64::NAN,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::INFINITY,
            ],
        );
        assert_elements(
            &source.scale(2.0).unwrap(),
            &[
                -0.0,
                0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::INFINITY,
            ],
        );
    }

    #[test]
    fn scale_rounds_subnormal_ties_to_signed_zero() {
        let minimum = f64::from_bits(1);
        let source = values(vec![
            minimum,
            -minimum,
            minimum * 2.0,
            -minimum * 2.0,
            0.0,
            -0.0,
        ]);
        assert_elements(
            &source.scale(0.5).unwrap(),
            &[0.0, -0.0, minimum, -minimum, 0.0, -0.0],
        );
    }

    #[test]
    fn arithmetic_accepts_the_same_container_as_both_operands() {
        let source = values(vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0]);
        assert_elements(
            &source.add(&source).unwrap(),
            &[2.0, -4.0, 6.0, -8.0, 10.0, -12.0],
        );
        assert_elements(&source.sub(&source).unwrap(), &[0.0; 6]);
    }

    #[test]
    fn arithmetic_rejects_mismatches_on_either_axis() {
        for (left_rows, left_cols, right_rows, right_cols) in [
            (0, 3, 0, 4),
            (3, 0, 4, 0),
            (1, 2, 1, 3),
            (2, 1, 3, 1),
            (2, 3, 3, 2),
        ] {
            let left =
                Matrix::from_vec(left_rows, left_cols, vec![f64::NAN; left_rows * left_cols])
                    .unwrap();
            let right = Matrix::from_vec(
                right_rows,
                right_cols,
                vec![f64::NAN; right_rows * right_cols],
            )
            .unwrap();
            for result in [left.add(&right), left.sub(&right)] {
                assert!(matches!(result, Err(MatrixArithmeticError::ShapeMismatch {
                    left_rows: a, left_cols: b, right_rows: c, right_cols: d,
                }) if (a,b,c,d) == (left_rows,left_cols,right_rows,right_cols)));
            }
            assert!(left.elements.iter().all(|value| value.is_nan()));
            assert!(right.elements.iter().all(|value| value.is_nan()));
        }
    }

    #[test]
    fn arithmetic_preserves_every_empty_shape() {
        for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
            let empty = Matrix::from_vec(rows, cols, Vec::new()).unwrap();
            for output in [
                empty.add(&empty).unwrap(),
                empty.sub(&empty).unwrap(),
                empty.scale(f64::NAN).unwrap(),
            ] {
                assert_eq!((output.rows, output.cols), (rows, cols));
                assert!(output.elements.is_empty());
                assert_eq!(output.elements.capacity(), 0);
            }
        }
    }
}

#[cfg(all(test, feature = "linalg"))]
mod product_tests {
    use super::*;

    const MODES: [DotAccumulation; 2] =
        [DotAccumulation::Compensated, DotAccumulation::Uncompensated];

    fn assert_values(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            if expected.is_nan() {
                assert!(actual.is_nan(), "element {index}");
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits(), "element {index}");
            }
        }
    }

    #[test]
    fn products_preserve_rectangular_coordinate_order() {
        let left = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let right = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let vector = Vector::from_vec(vec![2.0, -1.0, 3.0]);
        for mode in MODES {
            let product = left.matmul_using(&right, mode).unwrap();
            assert_eq!((product.rows, product.cols), (2, 2));
            assert_values(&product.elements, &[58.0, 64.0, 139.0, 154.0]);
            assert_eq!(
                left.matvec_using(&vector, mode).unwrap(),
                Vector::from_vec(vec![9.0, 21.0])
            );
        }
    }

    #[test]
    fn matrix_products_are_not_commutative() {
        let left = Matrix::from_vec(2, 2, vec![1.0, 2.0, 0.0, 1.0]).unwrap();
        let right = Matrix::from_vec(2, 2, vec![1.0, 0.0, 3.0, 1.0]).unwrap();
        for mode in MODES {
            assert_values(
                &left.matmul_using(&right, mode).unwrap().elements,
                &[7.0, 2.0, 3.0, 1.0],
            );
            assert_values(
                &right.matmul_using(&left, mode).unwrap().elements,
                &[1.0, 2.0, 3.0, 7.0],
            );
        }
    }

    #[test]
    fn products_cover_every_accumulator_tail_with_exact_dyadics() {
        for inner in (0..=17).chain(31..=33) {
            let left = Matrix::from_vec(
                2,
                inner,
                (0..2)
                    .flat_map(|row| (0..inner).map(move |k| (row + 1) as f64 * k as f64 / 4.0))
                    .collect(),
            )
            .unwrap();
            let right = Matrix::from_vec(
                inner,
                3,
                (0..inner)
                    .flat_map(|k| {
                        (0..3).map(move |col| (col + 1) as f64 * (2 * k as i64 - 1) as f64 / 8.0)
                    })
                    .collect(),
            )
            .unwrap();
            let vector = Vector::from_vec(
                (0..inner)
                    .map(|k| (2 * k as i64 - 1) as f64 / 8.0)
                    .collect(),
            );
            let n = inner as i64;
            let sum_k = n * (n - 1) / 2;
            let sum_k_squared = n * (n - 1) * (2 * n - 1) / 6;
            let reference = (2 * sum_k_squared - sum_k) as f64 / 32.0;
            for mode in MODES {
                let product = left.matmul_using(&right, mode).unwrap();
                let output = left.matvec_using(&vector, mode).unwrap();
                for row in 0..2 {
                    assert_eq!(output[row], (row + 1) as f64 * reference);
                    for col in 0..3 {
                        assert_eq!(
                            product[(row, col)],
                            ((row + 1) * (col + 1)) as f64 * reference
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn zero_output_shapes_preserve_extreme_axes() {
        for mode in MODES {
            for (rows, inner, cols) in [(0, 0, usize::MAX), (usize::MAX, 0, 0), (0, usize::MAX, 0)]
            {
                let left = Matrix::from_vec(rows, inner, vec![]).unwrap();
                let right = Matrix::from_vec(inner, cols, vec![]).unwrap();
                let output = left.matmul_using(&right, mode).unwrap();
                assert_eq!((output.rows, output.cols), (rows, cols));
                assert!(output.is_empty());
            }
            let matrix = Matrix::from_vec(0, 2, vec![]).unwrap();
            assert!(
                matrix
                    .matvec_using(&Vector::from_vec(vec![f64::NAN, f64::INFINITY]), mode)
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn empty_inner_dimension_produces_positive_zeros() {
        let left = Matrix::from_vec(3, 0, vec![]).unwrap();
        let right = Matrix::from_vec(0, 2, vec![]).unwrap();
        for mode in MODES {
            let output = left.matmul_using(&right, mode).unwrap();
            assert_eq!((output.rows, output.cols), (3, 2));
            assert_values(&output.elements, &[0.0; 6]);
            let output = left.matvec_using(&Vector::from_vec(vec![]), mode).unwrap();
            assert_eq!(output.len(), 3);
            for index in 0..3 {
                assert_eq!(output[index].to_bits(), 0.0_f64.to_bits());
            }
        }
    }

    #[test]
    fn matrix_product_checks_compatibility_before_output_sizes_and_values() {
        for mode in MODES {
            let left = Matrix::from_vec(usize::MAX, 0, vec![]).unwrap();
            let right = Matrix::from_vec(1, 2, vec![f64::NAN, f64::INFINITY]).unwrap();
            assert!(matches!(
                left.matmul_using(&right, mode),
                Err(MatrixProductError::ShapeMismatch {
                    left_rows: usize::MAX,
                    left_cols: 0,
                    right_rows: 1,
                    right_cols: 2,
                })
            ));
            let left = Matrix::from_vec(0, 1, vec![]).unwrap();
            let right = Matrix::from_vec(2, 0, vec![]).unwrap();
            assert!(matches!(
                left.matmul_using(&right, mode),
                Err(MatrixProductError::ShapeMismatch {
                    left_rows: 0,
                    left_cols: 1,
                    right_rows: 2,
                    right_cols: 0,
                })
            ));
        }
    }

    #[test]
    fn matrix_vector_checks_compatibility_before_output_layout_and_values() {
        for mode in MODES {
            let matrix = Matrix::from_vec(usize::MAX, 0, vec![]).unwrap();
            let vector = Vector::from_vec(vec![f64::NAN]);
            assert!(matches!(
                matrix.matvec_using(&vector, mode),
                Err(MatrixVectorProductError::ShapeMismatch {
                    matrix_rows: usize::MAX,
                    matrix_cols: 0,
                    vector_len: 1,
                })
            ));
            let matrix = Matrix::from_vec(0, 2, vec![]).unwrap();
            assert!(matches!(
                matrix.matvec_using(&vector, mode),
                Err(MatrixVectorProductError::ShapeMismatch {
                    matrix_rows: 0,
                    matrix_cols: 2,
                    vector_len: 1,
                })
            ));
            assert!(vector[0].is_nan());
        }
    }

    #[test]
    fn matrix_product_rejects_output_count_overflow() {
        let left = Matrix::from_vec(usize::MAX, 0, vec![]).unwrap();
        let right = Matrix::from_vec(0, 2, vec![]).unwrap();
        for mode in MODES {
            assert!(matches!(
                left.matmul_using(&right, mode),
                Err(MatrixProductError::SizeOverflow {
                    rows: usize::MAX,
                    cols: 2,
                })
            ));
        }
    }

    #[test]
    fn products_reject_unrepresentable_layout_before_reservation() {
        let count = isize::MAX as usize / size_of::<f64>() + 1;
        let left = Matrix::from_vec(count, 0, vec![]).unwrap();
        let right = Matrix::from_vec(0, 1, vec![]).unwrap();
        for mode in MODES {
            assert!(
                matches!(left.matmul_using(&right, mode), Err(MatrixProductError::Allocation {
                source: AllocationError::BufferTooLarge {element_count, element_size},
            }) if element_count == count && element_size == size_of::<f64>())
            );
            assert!(
                matches!(left.matvec_using(&Vector::from_vec(vec![]), mode), Err(MatrixVectorProductError::Allocation {
                source: AllocationError::BufferTooLarge {element_count, element_size},
            }) if element_count == count && element_size == size_of::<f64>())
            );
        }
    }

    #[test]
    fn compensated_products_recover_small_contributions_in_inner_order() {
        let left = Matrix::from_vec(2, 3, vec![1e16, 1.0, -1e16, -1e16, 2.0, 1e16]).unwrap();
        let right = Matrix::from_vec(3, 2, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0]).unwrap();
        let vector = Vector::from_vec(vec![1.0; 3]);
        assert_values(
            &left.matmul(&right).unwrap().elements,
            &[1.0, 2.0, 2.0, 4.0],
        );
        assert_eq!(
            left.matvec(&vector).unwrap(),
            Vector::from_vec(vec![1.0, 2.0])
        );
    }

    #[test]
    fn compensated_products_keep_permanent_fallback_and_later_nan() {
        let left = Matrix::from_vec(
            2,
            4,
            vec![1e308, 1e308, -1e308, 0.0, 1e308, 1e308, -1e308, f64::NAN],
        )
        .unwrap();
        let right = Matrix::from_vec(4, 1, vec![1.0; 4]).unwrap();
        let vector = Vector::from_vec(vec![1.0; 4]);
        assert_values(
            &left.matmul(&right).unwrap().elements,
            &[f64::INFINITY, f64::NAN],
        );
        let output = left.matvec(&vector).unwrap();
        assert_eq!(output[0], f64::INFINITY);
        assert!(output[1].is_nan());
    }

    #[test]
    fn products_do_not_recover_rounded_product_residuals() {
        let delta = 2.0_f64.powi(-52);
        let left = Matrix::from_vec(1, 2, vec![1.0 + delta, -1.0]).unwrap();
        let right = Matrix::from_vec(2, 1, vec![1.0 - delta, 1.0]).unwrap();
        let vector = Vector::from_vec(vec![1.0 - delta, 1.0]);
        for mode in MODES {
            assert_eq!(
                left.matmul_using(&right, mode).unwrap()[(0, 0)].to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(
                left.matvec_using(&vector, mode).unwrap()[0].to_bits(),
                0.0_f64.to_bits()
            );
        }
    }

    #[test]
    fn products_propagate_special_values_per_output_without_zero_shortcuts() {
        let left = Matrix::from_vec(2, 2, vec![1.0, 0.0, f64::INFINITY, 1.0]).unwrap();
        let right = Matrix::from_vec(2, 3, vec![2.0, 0.0, 1.0, 3.0, 1.0, f64::NAN]).unwrap();
        for mode in MODES {
            assert_values(
                &left.matmul_using(&right, mode).unwrap().elements,
                &[2.0, 0.0, f64::NAN, f64::INFINITY, f64::NAN, f64::NAN],
            );
            let output = left
                .matvec_using(&Vector::from_vec(vec![0.0, 1.0]), mode)
                .unwrap();
            assert_eq!(output[0].to_bits(), 0.0_f64.to_bits());
            assert!(output[1].is_nan());
            let opposing = Matrix::from_vec(1, 2, vec![f64::INFINITY, f64::NEG_INFINITY]).unwrap();
            assert!(
                opposing
                    .matmul_using(&Matrix::from_vec(2, 1, vec![1.0, 1.0]).unwrap(), mode)
                    .unwrap()[(0, 0)]
                    .is_nan()
            );
            assert!(
                opposing
                    .matvec_using(&Vector::from_vec(vec![1.0, 1.0]), mode)
                    .unwrap()[0]
                    .is_nan()
            );
        }
    }

    #[test]
    fn products_accept_overflow_underflow_and_signed_zero() {
        for mode in MODES {
            for (left, right, expected) in [
                (f64::MAX, 2.0, f64::INFINITY),
                (f64::from_bits(1), 0.5, 0.0),
                (-0.0, 1.0, 0.0),
            ] {
                let matrix = Matrix::from_vec(1, 1, vec![left]).unwrap();
                let rhs = Matrix::from_vec(1, 1, vec![right]).unwrap();
                assert_eq!(
                    matrix.matmul_using(&rhs, mode).unwrap()[(0, 0)].to_bits(),
                    expected.to_bits()
                );
                assert_eq!(
                    matrix
                        .matvec_using(&Vector::from_vec(vec![right]), mode)
                        .unwrap()[0]
                        .to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    #[test]
    fn product_defaults_match_compensated_selection() {
        for first in [1.0, 1e16, f64::INFINITY, f64::NAN] {
            let left = Matrix::from_vec(1, 3, vec![first, 1.0, -first]).unwrap();
            let right = Matrix::from_vec(3, 1, vec![1.0; 3]).unwrap();
            let vector = Vector::from_vec(vec![1.0; 3]);
            let expected = left
                .matmul_using(&right, DotAccumulation::Compensated)
                .unwrap();
            assert_values(&left.matmul(&right).unwrap().elements, &expected.elements);
            let expected = left
                .matvec_using(&vector, DotAccumulation::Compensated)
                .unwrap();
            assert_values(&[left.matvec(&vector).unwrap()[0]], &[expected[0]]);
        }
    }

    #[test]
    fn products_own_independent_results_and_preserve_inputs() {
        let left = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let vector = Vector::from_vec(vec![5.0, 6.0]);
        for mode in MODES {
            let mut product = left.matmul_using(&right, mode).unwrap();
            let mut output = left.matvec_using(&vector, mode).unwrap();
            product[(0, 0)] = 99.0;
            output[0] = 88.0;
            assert_values(&left.elements, &[1.0, 2.0, 3.0, 4.0]);
            assert_values(&right.elements, &[5.0, 6.0, 7.0, 8.0]);
            assert_eq!(vector, Vector::from_vec(vec![5.0, 6.0]));
            assert_values(&product.elements, &[99.0, 22.0, 43.0, 50.0]);
            assert_eq!(output, Vector::from_vec(vec![88.0, 39.0]));
            assert!(
                left.matmul_using(&Matrix::from_vec(1, 1, vec![f64::NAN]).unwrap(), mode)
                    .is_err()
            );
            assert!(
                left.matvec_using(&Vector::from_vec(vec![f64::NAN]), mode)
                    .is_err()
            );
            assert_values(&left.elements, &[1.0, 2.0, 3.0, 4.0]);
        }
    }
}
