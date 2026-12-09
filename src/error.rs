//! Errors returned by Calciria operations.

use std::error::Error;
use std::fmt;

/// An error returned by [`Matrix::from_vec`](crate::Matrix::from_vec).
///
/// [`Error::source`] returns `None`. Use the variant fields to inspect an
/// error programmatically.
///
/// # Examples
///
/// Downstream matches need a wildcard arm to cover future variants.
///
/// ```
/// use calciria::Matrix;
/// use calciria::error::MatrixConstructionError;
///
/// fn main() {
///     let error = Matrix::from_vec(2, 3, vec![10]).unwrap_err();
///     match error {
///         MatrixConstructionError::SizeOverflow { rows, cols } => {
///             panic!("overflowing shape {rows} x {cols}");
///         }
///         MatrixConstructionError::ElementCountMismatch { expected, actual, .. } => {
///             assert_eq!((expected, actual), (6, 1));
///         }
///         _ => panic!("unexpected matrix construction error"),
///     }
/// }
/// ```
///
/// Listing the current variants alone gives a non-exhaustive match.
///
/// ```compile_fail,E0004
/// use calciria::Matrix;
/// use calciria::error::MatrixConstructionError;
///
/// fn main() {
///     let error = Matrix::from_vec(2, 3, vec![10]).unwrap_err();
///     match error {
///         MatrixConstructionError::SizeOverflow { rows, cols } => {
///             panic!("overflowing shape {rows} x {cols}");
///         }
///         MatrixConstructionError::ElementCountMismatch { expected, actual, .. } => {
///             assert_eq!((expected, actual), (6, 1));
///         }
///     }
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixConstructionError {
    /// The product of the supplied dimensions exceeds `usize::MAX`.
    SizeOverflow {
        /// The supplied number of rows.
        rows: usize,
        /// The supplied number of columns.
        cols: usize,
    },
    /// The number of input elements differs from the shape's element count.
    ElementCountMismatch {
        /// The supplied number of rows.
        rows: usize,
        /// The supplied number of columns.
        cols: usize,
        /// The number of elements required by the supplied shape.
        expected: usize,
        /// The number of elements in the input vector.
        actual: usize,
    },
}

impl fmt::Display for MatrixConstructionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow { rows, cols } => write!(
                formatter,
                "the number of elements for a {rows} x {cols} matrix exceeds usize::MAX"
            ),
            Self::ElementCountMismatch {
                rows,
                cols,
                expected,
                actual,
            } => write!(
                formatter,
                "a {rows} x {cols} matrix requires {expected} elements, but received {actual}"
            ),
        }
    }
}

impl Error for MatrixConstructionError {}

/// An error returned by [`Matrix::get`](crate::Matrix::get) or
/// [`Matrix::get_mut`](crate::Matrix::get_mut).
///
/// [`Error::source`] returns `None`. Use the variant fields to inspect an
/// error programmatically.
///
/// # Examples
///
/// Downstream matches need a wildcard arm to cover future variants.
///
/// ```
/// use calciria::Matrix;
/// use calciria::error::MatrixAccessError;
///
/// fn main() {
///     let matrix = Matrix::from_vec(1, 2, vec![10, 20]).unwrap();
///     match matrix.get(0, 2).unwrap_err() {
///         MatrixAccessError::OutOfBounds { row, col, rows, cols } => {
///             assert_eq!((row, col, rows, cols), (0, 2, 1, 2));
///         }
///         _ => panic!("unexpected matrix access error"),
///     }
/// }
/// ```
///
/// Listing the current variant alone gives a non-exhaustive match.
///
/// ```compile_fail,E0004
/// use calciria::Matrix;
/// use calciria::error::MatrixAccessError;
///
/// fn main() {
///     let matrix = Matrix::from_vec(1, 2, vec![10, 20]).unwrap();
///     match matrix.get(0, 2).unwrap_err() {
///         MatrixAccessError::OutOfBounds { row, col, rows, cols } => {
///             assert_eq!((row, col, rows, cols), (0, 2, 1, 2));
///         }
///     }
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixAccessError {
    /// One or both coordinates are outside the corresponding dimensions.
    OutOfBounds {
        /// The supplied zero-based row index.
        row: usize,
        /// The supplied zero-based column index.
        col: usize,
        /// The number of rows in the matrix.
        rows: usize,
        /// The number of columns in the matrix.
        cols: usize,
    },
}

impl fmt::Display for MatrixAccessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds {
                row,
                col,
                rows,
                cols,
            } => write!(
                formatter,
                "coordinate ({row}, {col}) is out of bounds for a {rows} x {cols} matrix"
            ),
        }
    }
}

impl Error for MatrixAccessError {}

/// An error returned by [`Vector::get`](crate::Vector::get) or
/// [`Vector::get_mut`](crate::Vector::get_mut).
///
/// [`Error::source`] returns `None`. Use the variant fields to inspect an
/// error programmatically.
///
/// # Examples
///
/// Downstream matches need a wildcard arm to cover future variants.
///
/// ```
/// use calciria::Vector;
/// use calciria::error::VectorAccessError;
///
/// fn main() {
///     let values = Vector::from_vec(vec![10]);
///     let error = values.get(1).unwrap_err();
///     match error {
///         VectorAccessError::OutOfBounds { index, len } => {
///             assert_eq!((index, len), (1, 1));
///         }
///         _ => panic!("unexpected vector access error"),
///     }
/// }
/// ```
///
/// Omitting the wildcard arm makes the match non-exhaustive.
///
/// ```compile_fail,E0004
/// use calciria::Vector;
/// use calciria::error::VectorAccessError;
///
/// fn main() {
///     let values = Vector::from_vec(vec![10]);
///     let error = values.get(1).unwrap_err();
///     match error {
///         VectorAccessError::OutOfBounds { index, len } => {
///             assert_eq!((index, len), (1, 1));
///         }
///     }
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum VectorAccessError {
    /// The supplied index is greater than or equal to the vector length.
    OutOfBounds {
        /// The supplied zero-based index.
        index: usize,
        /// The number of elements in the vector.
        len: usize,
    },
}

impl fmt::Display for VectorAccessError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { index, len } => {
                write!(
                    formatter,
                    "index {index} is out of bounds for a vector of length {len}"
                )
            }
        }
    }
}

impl Error for VectorAccessError {}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::{MatrixAccessError, MatrixConstructionError, VectorAccessError};

    #[test]
    fn matrix_construction_errors_have_diagnostics_and_no_source() {
        let overflow = MatrixConstructionError::SizeOverflow {
            rows: usize::MAX,
            cols: 2,
        };
        let mismatch = MatrixConstructionError::ElementCountMismatch {
            rows: 13,
            cols: 11,
            expected: 143,
            actual: 100,
        };
        for (error, fields) in [
            (&overflow as &dyn Error, vec![usize::MAX, 2]),
            (&mismatch as &dyn Error, vec![13, 11, 143, 100]),
        ] {
            assert!(error.source().is_none());
            let message = error.to_string();
            for field in fields {
                assert!(message.contains(&field.to_string()));
            }
        }
    }

    #[test]
    fn matrix_access_error_has_diagnostics_and_no_source() {
        let error = MatrixAccessError::OutOfBounds {
            row: 17,
            col: 19,
            rows: 11,
            cols: 13,
        };
        let error: &dyn Error = &error;
        assert!(error.source().is_none());
        let message = error.to_string();
        for field in ["17", "19", "11", "13"] {
            assert!(message.contains(field));
        }
    }

    #[test]
    fn access_error_has_diagnostics_and_no_source() {
        let error = VectorAccessError::OutOfBounds { index: 42, len: 3 };
        let error: &dyn Error = &error;
        assert!(error.source().is_none());

        let message = error.to_string();
        assert!(message.contains("42"));
        assert!(message.contains('3'));
    }
}
