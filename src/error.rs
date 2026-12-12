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

/// A failure to create a library-owned numerical buffer.
///
/// Counts are measured in elements and element sizes in bytes. Layout errors
/// have no source. A reservation error exposes the original
/// [`std::collections::TryReserveError`] through [`Error::source`].
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::AllocationError;
///
/// fn requested_count(error: &AllocationError) -> Option<usize> {
///     match error {
///         AllocationError::BufferTooLarge { element_count, .. }
///         | AllocationError::ReservationFailed { element_count, .. } => Some(*element_count),
///         _ => None,
///     }
/// }
///
/// let error = AllocationError::BufferTooLarge { element_count: usize::MAX, element_size: 8 };
/// assert_eq!(requested_count(&error), Some(usize::MAX));
/// ```
///
/// Listing the current variants alone gives a non-exhaustive match.
///
/// ```compile_fail,E0004
/// use calciria::error::AllocationError;
///
/// fn requested_count(error: &AllocationError) -> Option<usize> {
///     match error {
///         AllocationError::BufferTooLarge { element_count, .. }
///         | AllocationError::ReservationFailed { element_count, .. } => Some(*element_count),
///     }
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum AllocationError {
    /// The requested element count and size exceed a representable array layout.
    BufferTooLarge {
        element_count: usize,
        element_size: usize,
    },
    /// Fallible reservation rejected the request after layout validation.
    ReservationFailed {
        element_count: usize,
        element_size: usize,
        source: std::collections::TryReserveError,
    },
}

impl fmt::Display for AllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooLarge {
                element_count,
                element_size,
            } => write!(
                formatter,
                "a buffer for {element_count} elements of {element_size} bytes exceeds the allocation layout limit"
            ),
            Self::ReservationFailed {
                element_count,
                element_size,
                source,
            } => write!(
                formatter,
                "failed to reserve a buffer for {element_count} elements of {element_size} bytes: {source}"
            ),
        }
    }
}

impl Error for AllocationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::BufferTooLarge { .. } => None,
            Self::ReservationFailed { source, .. } => Some(source),
        }
    }
}

/// A failure to initialize an `f64` matrix with zeros or an identity diagonal.
///
/// Requires the `linalg` feature. Dimension-product overflow is reported before
/// allocation. An allocation failure exposes [`AllocationError`] as its source.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::MatrixInitializationError;
///
/// fn overflowing_shape(error: &MatrixInitializationError) -> Option<(usize, usize)> {
///     match error {
///         MatrixInitializationError::SizeOverflow { rows, cols } => Some((*rows, *cols)),
///         MatrixInitializationError::Allocation { .. } => None,
///         _ => None,
///     }
/// }
///
/// let error = MatrixInitializationError::SizeOverflow { rows: usize::MAX, cols: 2 };
/// assert_eq!(overflowing_shape(&error), Some((usize::MAX, 2)));
/// ```
///
/// Listing the current variants alone gives a non-exhaustive match.
///
/// ```compile_fail,E0004
/// use calciria::error::MatrixInitializationError;
///
/// fn overflowing_shape(error: &MatrixInitializationError) -> Option<(usize, usize)> {
///     match error {
///         MatrixInitializationError::SizeOverflow { rows, cols } => Some((*rows, *cols)),
///         MatrixInitializationError::Allocation { .. } => None,
///     }
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixInitializationError {
    /// The product of the supplied row and column counts exceeds `usize::MAX`.
    SizeOverflow { rows: usize, cols: usize },
    /// The result buffer could not be created.
    Allocation { source: AllocationError },
}

#[cfg(feature = "linalg")]
impl fmt::Display for MatrixInitializationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow { rows, cols } => write!(
                formatter,
                "the number of elements for a {rows} x {cols} matrix exceeds usize::MAX"
            ),
            Self::Allocation { source } => {
                write!(formatter, "matrix initialization failed: {source}")
            }
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for MatrixInitializationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::SizeOverflow { .. } => None,
            Self::Allocation { source } => Some(source),
        }
    }
}

#[cfg(feature = "linalg")]
impl From<AllocationError> for MatrixInitializationError {
    fn from(source: AllocationError) -> Self {
        Self::Allocation { source }
    }
}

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

#[cfg(test)]
mod allocation_tests {
    use std::collections::TryReserveError;
    use std::error::Error;

    use super::AllocationError;

    fn capacity_error() -> TryReserveError {
        Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err()
    }

    #[test]
    fn layout_error_has_request_diagnostics_and_no_source() {
        let error = AllocationError::BufferTooLarge {
            element_count: 1701,
            element_size: 8,
        };
        let message = error.to_string();
        assert!(message.contains("1701"));
        assert!(message.contains('8'));
        assert!(error.source().is_none());
    }

    #[test]
    fn reservation_error_preserves_request_and_underlying_error() {
        let source = capacity_error();
        let source_message = source.to_string();
        let error = AllocationError::ReservationFailed {
            element_count: 37,
            element_size: 8,
            source,
        };
        let message = error.to_string();
        assert!(message.contains("37"));
        assert!(message.contains('8'));
        assert!(message.contains(&source_message));
        let source = error.source().unwrap();
        assert!(source.downcast_ref::<TryReserveError>().is_some());
        assert_eq!(source.to_string(), source_message);
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn initialization_size_error_has_shape_diagnostics_and_no_source() {
        let error = super::MatrixInitializationError::SizeOverflow {
            rows: usize::MAX,
            cols: 17,
        };
        let message = error.to_string();
        assert!(message.contains(&usize::MAX.to_string()));
        assert!(message.contains("17"));
        assert!(error.source().is_none());
    }

    #[cfg(feature = "linalg")]
    #[test]
    fn initialization_error_preserves_both_allocation_variants_and_source_chain() {
        use super::MatrixInitializationError;

        let layout = AllocationError::BufferTooLarge {
            element_count: 41,
            element_size: 8,
        };
        let wrapped = MatrixInitializationError::from(layout);
        assert!(matches!(
            wrapped,
            MatrixInitializationError::Allocation {
                source: AllocationError::BufferTooLarge {
                    element_count: 41,
                    element_size: 8
                }
            }
        ));
        let source = wrapped.source().unwrap();
        assert!(source.downcast_ref::<AllocationError>().is_some());
        assert!(source.source().is_none());
        assert!(wrapped.to_string().contains(&source.to_string()));

        let reservation = AllocationError::ReservationFailed {
            element_count: 43,
            element_size: 8,
            source: capacity_error(),
        };
        let wrapped = MatrixInitializationError::from(reservation);
        let source = wrapped.source().unwrap();
        assert!(matches!(
            source.downcast_ref::<AllocationError>().unwrap(),
            AllocationError::ReservationFailed {
                element_count: 43,
                element_size: 8,
                ..
            }
        ));
        assert!(
            source
                .source()
                .unwrap()
                .downcast_ref::<TryReserveError>()
                .is_some()
        );
        assert!(wrapped.to_string().contains(&source.to_string()));
    }
}
