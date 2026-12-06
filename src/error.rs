//! Errors returned by Calciria operations.

use std::error::Error;
use std::fmt;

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

    use super::VectorAccessError;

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
