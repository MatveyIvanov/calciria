//! Errors returned by Calciria operations.

use std::error::Error;
use std::fmt;

#[cfg(feature = "linalg")]
pub use crate::lu::error::{LuConversionError, LuError, LuStage};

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

/// An invalid argument to [`ComparisonTolerance::new`](crate::ComparisonTolerance::new).
///
/// Requires `linalg`. [`Error::source`] returns `None`. Variant fields retain
/// the supplied values, including non-finite values.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::ComparisonTolerance;
/// use calciria::error::ToleranceError;
///
/// match ComparisonTolerance::new(0.0, 1.0).unwrap_err() {
///     ToleranceError::InvalidAbsolute { value } => panic!("invalid absolute: {value}"),
///     ToleranceError::InvalidRelative { value } => assert_eq!(value, 1.0),
///     _ => panic!("unexpected tolerance error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::ComparisonTolerance;
/// use calciria::error::ToleranceError;
///
/// match ComparisonTolerance::new(0.0, 1.0).unwrap_err() {
///     ToleranceError::InvalidAbsolute { value } => panic!("invalid absolute: {value}"),
///     ToleranceError::InvalidRelative { value } => assert_eq!(value, 1.0),
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum ToleranceError {
    /// The absolute tolerance is negative or non-finite.
    InvalidAbsolute {
        /// The supplied absolute tolerance.
        value: f64,
    },
    /// The relative tolerance is non-finite or outside `[0, 1)`.
    InvalidRelative {
        /// The supplied relative tolerance.
        value: f64,
    },
}

#[cfg(feature = "linalg")]
impl fmt::Display for ToleranceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAbsolute { value } => write!(
                formatter,
                "absolute tolerance must be finite and nonnegative, but received {value}"
            ),
            Self::InvalidRelative { value } => write!(
                formatter,
                "relative tolerance must be finite and in [0, 1), but received {value}"
            ),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for ToleranceError {}

/// Incompatible shapes in [`Matrix::approx_eq`](crate::Matrix::approx_eq).
///
/// Requires `linalg`. [`Error::source`] returns `None`. Left dimensions belong
/// to the method receiver, and right dimensions belong to the other operand.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::MatrixComparisonError;
///
/// let error = MatrixComparisonError::ShapeMismatch {
///     left_rows: 2, left_cols: 3, right_rows: 3, right_cols: 2,
/// };
/// match error {
///     MatrixComparisonError::ShapeMismatch { left_rows, right_rows, .. } => {
///         assert_eq!((left_rows, right_rows), (2, 3));
///     }
///     _ => panic!("unexpected matrix comparison error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::MatrixComparisonError;
///
/// let error = MatrixComparisonError::ShapeMismatch {
///     left_rows: 2, left_cols: 3, right_rows: 3, right_cols: 2,
/// };
/// match error {
///     MatrixComparisonError::ShapeMismatch { left_rows, right_rows, .. } => {
///         assert_eq!((left_rows, right_rows), (2, 3));
///     }
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixComparisonError {
    /// The matrices differ in their row count, column count, or both.
    ShapeMismatch {
        /// The number of rows in the left operand.
        left_rows: usize,
        /// The number of columns in the left operand.
        left_cols: usize,
        /// The number of rows in the right operand.
        right_rows: usize,
        /// The number of columns in the right operand.
        right_cols: usize,
    },
}

#[cfg(feature = "linalg")]
impl fmt::Display for MatrixComparisonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                left_rows,
                left_cols,
                right_rows,
                right_cols,
            } => write!(
                formatter,
                "cannot compare a {left_rows} x {left_cols} matrix with a {right_rows} x {right_cols} matrix"
            ),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for MatrixComparisonError {}

/// Incompatible lengths in [`Vector::approx_eq`](crate::Vector::approx_eq).
///
/// Requires `linalg`. [`Error::source`] returns `None`. The left length belongs
/// to the method receiver, and the right length belongs to the other operand.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::VectorComparisonError;
///
/// let error = VectorComparisonError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorComparisonError::LengthMismatch { left_len, right_len } => {
///         assert_eq!((left_len, right_len), (2, 3));
///     }
///     _ => panic!("unexpected vector comparison error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::VectorComparisonError;
///
/// let error = VectorComparisonError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorComparisonError::LengthMismatch { left_len, right_len } => {
///         assert_eq!((left_len, right_len), (2, 3));
///     }
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum VectorComparisonError {
    /// The vectors contain different numbers of elements.
    LengthMismatch {
        /// The number of elements in the left operand.
        left_len: usize,
        /// The number of elements in the right operand.
        right_len: usize,
    },
}

#[cfg(feature = "linalg")]
impl fmt::Display for VectorComparisonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                left_len,
                right_len,
            } => write!(
                formatter,
                "cannot compare a vector of length {left_len} with a vector of length {right_len}"
            ),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for VectorComparisonError {}

/// A failure in checked addition or subtraction of `f64` matrix values.
///
/// Requires `linalg`. Left dimensions belong to the receiver; right dimensions
/// belong to the other operand. A mismatch has no source error. An allocation
/// failure exposes [`AllocationError`] as its source.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::MatrixArithmeticError;
///
/// let error = MatrixArithmeticError::ShapeMismatch { left_rows: 2, left_cols: 3, right_rows: 3, right_cols: 2 };
/// match error {
///     MatrixArithmeticError::ShapeMismatch { .. } => {},
///     MatrixArithmeticError::Allocation { source } => panic!("allocation failed: {source}"),
///     _ => panic!("unexpected arithmetic error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::MatrixArithmeticError;
///
/// let error = MatrixArithmeticError::ShapeMismatch { left_rows: 2, left_cols: 3, right_rows: 3, right_cols: 2 };
/// match error {
///     MatrixArithmeticError::ShapeMismatch { .. } => {},
///     MatrixArithmeticError::Allocation { source } => panic!("allocation failed: {source}"),
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixArithmeticError {
    /// Both dimensions must agree.
    ShapeMismatch {
        left_rows: usize,
        left_cols: usize,
        right_rows: usize,
        right_cols: usize,
    },
    /// The result buffer could not be created.
    Allocation { source: AllocationError },
}

#[cfg(feature = "linalg")]
impl fmt::Display for MatrixArithmeticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                left_rows,
                left_cols,
                right_rows,
                right_cols,
            } => write!(
                formatter,
                "cannot combine a {left_rows} x {left_cols} matrix with a {right_rows} x {right_cols} matrix"
            ),
            Self::Allocation { source } => write!(formatter, "matrix arithmetic failed: {source}"),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for MatrixArithmeticError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ShapeMismatch { .. } => None,
            Self::Allocation { source } => Some(source),
        }
    }
}

#[cfg(feature = "linalg")]
impl From<AllocationError> for MatrixArithmeticError {
    fn from(source: AllocationError) -> Self {
        Self::Allocation { source }
    }
}

/// A failure in checked addition or subtraction of `f64` vector values.
///
/// Requires `linalg`. Left dimensions belong to the receiver; right dimensions
/// belong to the other operand. A mismatch has no source error. An allocation
/// failure exposes [`AllocationError`] as its source.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::VectorArithmeticError;
///
/// let error = VectorArithmeticError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorArithmeticError::LengthMismatch { .. } => {},
///     VectorArithmeticError::Allocation { source } => panic!("allocation failed: {source}"),
///     _ => panic!("unexpected arithmetic error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::VectorArithmeticError;
///
/// let error = VectorArithmeticError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorArithmeticError::LengthMismatch { .. } => {},
///     VectorArithmeticError::Allocation { source } => panic!("allocation failed: {source}"),
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum VectorArithmeticError {
    /// Both lengths must agree.
    LengthMismatch { left_len: usize, right_len: usize },
    /// The result buffer could not be created.
    Allocation { source: AllocationError },
}

#[cfg(feature = "linalg")]
impl fmt::Display for VectorArithmeticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                left_len,
                right_len,
            } => write!(
                formatter,
                "cannot combine a vector of length {left_len} with a vector of length {right_len}"
            ),
            Self::Allocation { source } => write!(formatter, "vector arithmetic failed: {source}"),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for VectorArithmeticError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::LengthMismatch { .. } => None,
            Self::Allocation { source } => Some(source),
        }
    }
}

#[cfg(feature = "linalg")]
impl From<AllocationError> for VectorArithmeticError {
    fn from(source: AllocationError) -> Self {
        Self::Allocation { source }
    }
}

/// Incompatible lengths in [`Vector::dot`](crate::Vector::dot).
///
/// Requires `linalg`. The left length belongs to the method receiver, and the
/// right length belongs to the other operand. [`Error::source`] returns `None`.
///
/// # Examples
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::VectorDotProductError;
///
/// let error = VectorDotProductError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorDotProductError::LengthMismatch { left_len, right_len } => {
///         assert_eq!((left_len, right_len), (2, 3));
///     }
///     _ => panic!("unexpected dot product error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::VectorDotProductError;
///
/// let error = VectorDotProductError::LengthMismatch { left_len: 2, right_len: 3 };
/// match error {
///     VectorDotProductError::LengthMismatch { left_len, right_len } => {
///         assert_eq!((left_len, right_len), (2, 3));
///     }
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum VectorDotProductError {
    /// The vectors contain different numbers of elements.
    LengthMismatch { left_len: usize, right_len: usize },
}

#[cfg(feature = "linalg")]
impl fmt::Display for VectorDotProductError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                left_len,
                right_len,
            } => write!(
                formatter,
                "cannot take the dot product of vectors with lengths {left_len} and {right_len}"
            ),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for VectorDotProductError {}

/// A failure in [`Matrix::matmul`](crate::Matrix::matmul) or its `_using` variant.
///
/// Requires `linalg`. Structural errors have no source. Allocation errors expose
/// [`AllocationError`] and retain any underlying reservation failure.
/// Dimensions in a shape mismatch describe the supplied operands.
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::MatrixProductError;
/// let error = MatrixProductError::ShapeMismatch { left_rows: 2, left_cols: 3, right_rows: 4, right_cols: 5 };
/// match error {
///     MatrixProductError::ShapeMismatch { .. } => {},
///     MatrixProductError::SizeOverflow { .. } => {},
///     MatrixProductError::Allocation { source } => panic!("allocation failed: {source}"),
///     _ => panic!("unexpected product error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::MatrixProductError;
/// let error = MatrixProductError::ShapeMismatch { left_rows: 2, left_cols: 3, right_rows: 4, right_cols: 5 };
/// match error {
///     MatrixProductError::ShapeMismatch { .. } => {},
///     MatrixProductError::SizeOverflow { .. } => {},
///     MatrixProductError::Allocation { source } => panic!("allocation failed: {source}"),
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixProductError {
    /// The inner dimensions do not agree.
    ShapeMismatch {
        left_rows: usize,
        left_cols: usize,
        right_rows: usize,
        right_cols: usize,
    },
    /// The output element count exceeds `usize::MAX`; dimensions describe the result.
    SizeOverflow { rows: usize, cols: usize },
    /// The result buffer could not be created.
    Allocation { source: AllocationError },
}

#[cfg(feature = "linalg")]
impl fmt::Display for MatrixProductError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                left_rows,
                left_cols,
                right_rows,
                right_cols,
            } => write!(
                formatter,
                "cannot multiply a {left_rows} x {left_cols} matrix by a {right_rows} x {right_cols} matrix"
            ),
            Self::SizeOverflow { rows, cols } => write!(
                formatter,
                "the number of elements for a {rows} x {cols} product exceeds usize::MAX"
            ),
            Self::Allocation { source } => write!(formatter, "matrix product failed: {source}"),
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for MatrixProductError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ShapeMismatch { .. } | Self::SizeOverflow { .. } => None,
            Self::Allocation { source } => Some(source),
        }
    }
}

#[cfg(feature = "linalg")]
impl From<AllocationError> for MatrixProductError {
    fn from(source: AllocationError) -> Self {
        Self::Allocation { source }
    }
}

/// A failure in [`Matrix::matvec`](crate::Matrix::matvec) or its `_using` variant.
///
/// Requires `linalg`. Structural errors have no source. Allocation errors expose
/// [`AllocationError`] and retain any underlying reservation failure.
/// Dimensions in a shape mismatch describe the supplied operands.
///
/// Downstream matches need a wildcard arm for future variants.
///
/// ```
/// use calciria::error::MatrixVectorProductError;
/// let error = MatrixVectorProductError::ShapeMismatch { matrix_rows: 2, matrix_cols: 3, vector_len: 4 };
/// match error {
///     MatrixVectorProductError::ShapeMismatch { .. } => {},
///     MatrixVectorProductError::Allocation { source } => panic!("allocation failed: {source}"),
///     _ => panic!("unexpected product error"),
/// }
/// ```
///
/// ```compile_fail,E0004
/// use calciria::error::MatrixVectorProductError;
/// let error = MatrixVectorProductError::ShapeMismatch { matrix_rows: 2, matrix_cols: 3, vector_len: 4 };
/// match error {
///     MatrixVectorProductError::ShapeMismatch { .. } => {},
///     MatrixVectorProductError::Allocation { source } => panic!("allocation failed: {source}"),
/// }
/// ```
#[cfg(feature = "linalg")]
#[derive(Debug)]
#[non_exhaustive]
pub enum MatrixVectorProductError {
    /// The inner dimensions do not agree.
    ShapeMismatch {
        matrix_rows: usize,
        matrix_cols: usize,
        vector_len: usize,
    },
    /// The result buffer could not be created.
    Allocation { source: AllocationError },
}

#[cfg(feature = "linalg")]
impl fmt::Display for MatrixVectorProductError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                matrix_rows,
                matrix_cols,
                vector_len,
            } => write!(
                formatter,
                "cannot multiply a {matrix_rows} x {matrix_cols} matrix by a vector of length {vector_len}"
            ),
            Self::Allocation { source } => {
                write!(formatter, "matrix-vector product failed: {source}")
            }
        }
    }
}

#[cfg(feature = "linalg")]
impl Error for MatrixVectorProductError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ShapeMismatch { .. } => None,
            Self::Allocation { source } => Some(source),
        }
    }
}

#[cfg(feature = "linalg")]
impl From<AllocationError> for MatrixVectorProductError {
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

#[cfg(all(test, feature = "linalg"))]
mod comparison_tests {
    use std::error::Error;

    use super::{MatrixComparisonError, ToleranceError, VectorComparisonError};

    #[test]
    fn tolerance_errors_describe_argument_and_value_without_source() {
        for (error, argument, value) in [
            (
                ToleranceError::InvalidAbsolute { value: -17.5 },
                "absolute",
                "-17.5",
            ),
            (
                ToleranceError::InvalidRelative { value: 1.25 },
                "relative",
                "1.25",
            ),
            (
                ToleranceError::InvalidRelative { value: f64::NAN },
                "relative",
                "NaN",
            ),
        ] {
            let error: &dyn Error = &error;
            assert!(error.source().is_none());
            let message = error.to_string();
            assert!(message.contains(argument));
            assert!(message.contains(value));
        }
    }

    #[test]
    fn matrix_comparison_error_has_both_shapes_and_no_source() {
        let error = MatrixComparisonError::ShapeMismatch {
            left_rows: 17,
            left_cols: 19,
            right_rows: 23,
            right_cols: 29,
        };
        let error: &dyn Error = &error;
        assert!(error.source().is_none());
        let message = error.to_string();
        for field in ["17", "19", "23", "29"] {
            assert!(message.contains(field));
        }
    }

    #[test]
    fn vector_comparison_error_has_both_lengths_and_no_source() {
        let error = VectorComparisonError::LengthMismatch {
            left_len: 17,
            right_len: 29,
        };
        let error: &dyn Error = &error;
        assert!(error.source().is_none());
        let message = error.to_string();
        assert!(message.contains("17"));
        assert!(message.contains("29"));
    }
}

#[cfg(all(test, feature = "linalg"))]
mod arithmetic_tests {
    use std::error::Error;

    use super::{AllocationError, MatrixArithmeticError, VectorArithmeticError};

    #[test]
    fn shape_errors_retain_dimensions_and_have_no_source() {
        let matrix = MatrixArithmeticError::ShapeMismatch {
            left_rows: 17,
            left_cols: 19,
            right_rows: 23,
            right_cols: 29,
        };
        let vector = VectorArithmeticError::LengthMismatch {
            left_len: 31,
            right_len: 37,
        };
        for (error, fields) in [
            (&matrix as &dyn Error, vec![17, 19, 23, 29]),
            (&vector as &dyn Error, vec![31, 37]),
        ] {
            assert!(error.source().is_none());
            let message = error.to_string();
            for field in fields {
                assert!(message.contains(&field.to_string()));
            }
        }
    }

    fn allocation_errors() -> [AllocationError; 2] {
        [
            AllocationError::BufferTooLarge {
                element_count: 41,
                element_size: 8,
            },
            AllocationError::ReservationFailed {
                element_count: 43,
                element_size: 8,
                source: Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err(),
            },
        ]
    }

    fn assert_allocation_source(error: &dyn Error, expected_count: usize, expected_source: &str) {
        let source = error.source().unwrap();
        let allocation = source.downcast_ref::<AllocationError>().unwrap();
        assert_eq!(source.to_string(), expected_source);
        assert!(error.to_string().contains(expected_source));
        match allocation {
            AllocationError::BufferTooLarge {
                element_count,
                element_size,
            } => {
                assert_eq!((*element_count, *element_size), (expected_count, 8));
                assert!(source.source().is_none());
            }
            AllocationError::ReservationFailed {
                element_count,
                element_size,
                ..
            } => {
                assert_eq!((*element_count, *element_size), (expected_count, 8));
                assert!(
                    source
                        .source()
                        .unwrap()
                        .downcast_ref::<std::collections::TryReserveError>()
                        .is_some()
                );
            }
        }
    }

    #[test]
    fn matrix_arithmetic_errors_preserve_allocation_variants_and_sources() {
        for (allocation, count) in allocation_errors().into_iter().zip([41, 43]) {
            let message = allocation.to_string();
            let error = MatrixArithmeticError::from(allocation);
            assert!(matches!(error, MatrixArithmeticError::Allocation { .. }));
            assert_allocation_source(&error, count, &message);
        }
    }

    #[test]
    fn vector_arithmetic_errors_preserve_allocation_variants_and_sources() {
        for (allocation, count) in allocation_errors().into_iter().zip([41, 43]) {
            let message = allocation.to_string();
            let error = VectorArithmeticError::from(allocation);
            assert!(matches!(error, VectorArithmeticError::Allocation { .. }));
            assert_allocation_source(&error, count, &message);
        }
    }
}

#[cfg(all(test, feature = "linalg"))]
mod dot_product_tests {
    use std::error::Error;

    use super::VectorDotProductError;

    #[test]
    fn dot_product_error_retains_lengths_and_has_no_source() {
        let error = VectorDotProductError::LengthMismatch {
            left_len: 17,
            right_len: 29,
        };
        assert!(matches!(
            error,
            VectorDotProductError::LengthMismatch {
                left_len: 17,
                right_len: 29
            }
        ));
        let error: &dyn Error = &error;
        assert!(error.source().is_none());
        let message = error.to_string();
        assert!(message.contains("17"));
        assert!(message.contains("29"));
    }
}

#[cfg(all(test, feature = "linalg"))]
mod product_error_tests {
    use super::{AllocationError, MatrixProductError, MatrixVectorProductError};
    use std::error::Error;

    #[test]
    fn structural_errors_expose_dimensions_without_sources() {
        let shape = MatrixProductError::ShapeMismatch {
            left_rows: 17,
            left_cols: 19,
            right_rows: 23,
            right_cols: 29,
        };
        let overflow = MatrixProductError::SizeOverflow {
            rows: usize::MAX,
            cols: 2,
        };
        let vector = MatrixVectorProductError::ShapeMismatch {
            matrix_rows: 31,
            matrix_cols: 37,
            vector_len: 41,
        };
        for (error, fields) in [
            (&shape as &dyn Error, vec![17, 19, 23, 29]),
            (&overflow as &dyn Error, vec![usize::MAX, 2]),
            (&vector as &dyn Error, vec![31, 37, 41]),
        ] {
            assert!(error.source().is_none());
            for field in fields {
                assert!(error.to_string().contains(&field.to_string()));
            }
        }
    }

    fn allocation_errors() -> [AllocationError; 2] {
        [
            AllocationError::BufferTooLarge {
                element_count: 43,
                element_size: 8,
            },
            AllocationError::ReservationFailed {
                element_count: 47,
                element_size: 8,
                source: Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err(),
            },
        ]
    }

    fn assert_source(error: &dyn Error, count: usize, message: &str) {
        assert!(error.to_string().contains(message));
        let source = error.source().unwrap();
        assert_eq!(source.to_string(), message);
        match source.downcast_ref::<AllocationError>().unwrap() {
            AllocationError::BufferTooLarge {
                element_count,
                element_size,
            } => {
                assert_eq!((*element_count, *element_size), (count, 8));
                assert!(source.source().is_none());
            }
            AllocationError::ReservationFailed {
                element_count,
                element_size,
                ..
            } => {
                assert_eq!((*element_count, *element_size), (count, 8));
                assert!(
                    source
                        .source()
                        .unwrap()
                        .downcast_ref::<std::collections::TryReserveError>()
                        .is_some()
                );
            }
        }
    }

    #[test]
    fn matrix_products_retain_allocation_details_and_source_chain() {
        for (allocation, count) in allocation_errors().into_iter().zip([43, 47]) {
            let message = allocation.to_string();
            let error = MatrixProductError::from(allocation);
            assert!(matches!(error, MatrixProductError::Allocation { .. }));
            assert_source(&error, count, &message);
        }
    }

    #[test]
    fn matrix_vector_products_retain_allocation_details_and_source_chain() {
        for (allocation, count) in allocation_errors().into_iter().zip([43, 47]) {
            let message = allocation.to_string();
            let error = MatrixVectorProductError::from(allocation);
            assert!(matches!(error, MatrixVectorProductError::Allocation { .. }));
            assert_source(&error, count, &message);
        }
    }
}
