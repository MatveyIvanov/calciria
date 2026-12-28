use std::{error::Error, fmt};

use crate::{AnyPivots, Lu, error::AllocationError};

/// A failure to construct an owned LU factorization.
///
/// Coordinates and steps are zero-based. Computation coordinates refer to
/// the working matrix after the current row swap. Only `Allocation` has an
/// underlying [`Error::source`]. Non-finite payloads retain the observed value;
/// NaN sign and payload bits are not guaranteed.
///
/// Downstream matches include a wildcard for future variants.
///
/// ```
/// use calciria::error::LuError;
/// let value = LuError::ZeroPivot { step: 0 };
/// match value {
///     LuError::NotSquare { .. } => (),
///     LuError::NonFiniteInput { .. } => (),
///     LuError::Allocation { .. } => (),
///     LuError::ZeroPivot { .. } => (),
///     LuError::NonFiniteComputation { .. } => (),
///     _ => (),
/// }
/// ```
///
/// Listing only the current variants is not exhaustive.
///
/// ```compile_fail,E0004
/// use calciria::error::LuError;
/// let value = LuError::ZeroPivot { step: 0 };
/// match value {
///     LuError::NotSquare { .. } => (),
///     LuError::NonFiniteInput { .. } => (),
///     LuError::Allocation { .. } => (),
///     LuError::ZeroPivot { .. } => (),
///     LuError::NonFiniteComputation { .. } => (),
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum LuError {
    /// The input dimensions differ.
    NotSquare { rows: usize, cols: usize },
    /// The first non-finite element in logical row-major order.
    NonFiniteInput { row: usize, col: usize, value: f64 },
    /// A factor or permutation buffer could not be allocated.
    Allocation { source: AllocationError },
    /// Strict construction encountered a computed zero pivot.
    ZeroPivot { step: usize },
    /// Arithmetic produced a non-finite value.
    NonFiniteComputation {
        step: usize,
        row: usize,
        col: usize,
        stage: LuStage,
        value: f64,
    },
}

/// The arithmetic operation that produced a non-finite LU value.
///
/// Downstream matches include a wildcard for future variants.
///
/// ```
/// use calciria::error::LuStage;
/// let value = LuStage::UpdateProduct;
/// match value {
///     LuStage::MultiplierDivision => (),
///     LuStage::UpdateProduct => (),
///     LuStage::UpdateSubtraction => (),
///     _ => (),
/// }
/// ```
///
/// Listing only the current variants is not exhaustive.
///
/// ```compile_fail,E0004
/// use calciria::error::LuStage;
/// let value = LuStage::UpdateProduct;
/// match value {
///     LuStage::MultiplierDivision => (),
///     LuStage::UpdateProduct => (),
///     LuStage::UpdateSubtraction => (),
/// }
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LuStage {
    /// Division at the below-diagonal coordinate `(row, step)`.
    MultiplierDivision,
    /// Multiplication for a trailing-submatrix update.
    UpdateProduct,
    /// Subtraction at the updated trailing coordinate.
    UpdateSubtraction,
}

/// A failed pivot-state transition retaining the unchanged general LU.
///
/// The owned factorization is recoverable data, not an error source.
///
/// Downstream matches include a wildcard for future variants.
///
/// ```
/// use calciria::error::LuConversionError;
/// let general = calciria::Matrix::from_vec(1, 1, vec![0.0]).unwrap()
///     .lu_allowing_zero_pivots().unwrap();
/// let value = general.into_nonzero_pivots().unwrap_err();
/// match value {
///     LuConversionError::ZeroPivot { .. } => (),
///     _ => (),
/// }
/// ```
///
/// Listing only the current variants is not exhaustive.
///
/// ```compile_fail,E0004
/// use calciria::error::LuConversionError;
/// let general = calciria::Matrix::from_vec(1, 1, vec![0.0]).unwrap()
///     .lu_allowing_zero_pivots().unwrap();
/// let value = general.into_nonzero_pivots().unwrap_err();
/// match value {
///     LuConversionError::ZeroPivot { .. } => (),
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum LuConversionError {
    /// The first computed zero on the stored upper diagonal.
    ZeroPivot { index: usize, lu: Lu<AnyPivots> },
}

impl LuConversionError {
    /// Borrows the original factorization without changing its state.
    pub fn lu(&self) -> &Lu<AnyPivots> {
        match self {
            Self::ZeroPivot { lu, .. } => lu,
        }
    }

    /// Recovers the original factorization, discarding the error diagnostics.
    pub fn into_lu(self) -> Lu<AnyPivots> {
        match self {
            Self::ZeroPivot { lu, .. } => lu,
        }
    }
}

impl From<AllocationError> for LuError {
    fn from(source: AllocationError) -> Self {
        Self::Allocation { source }
    }
}

impl fmt::Display for LuError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotSquare { rows, cols } => write!(
                formatter,
                "LU requires a square matrix, but received {rows} x {cols}"
            ),
            Self::NonFiniteInput { row, col, value } => write!(
                formatter,
                "LU input at ({row}, {col}) is not finite: {value}"
            ),
            Self::Allocation { source } => {
                write!(formatter, "LU buffer allocation failed: {source}")
            }
            Self::ZeroPivot { step } => {
                write!(formatter, "LU encountered a zero pivot at step {step}")
            }
            Self::NonFiniteComputation {
                step,
                row,
                col,
                stage,
                value,
            } => write!(
                formatter,
                "LU {stage:?} at step {step}, coordinate ({row}, {col}) produced {value}"
            ),
        }
    }
}

impl Error for LuError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Allocation { source } => Some(source),
            _ => None,
        }
    }
}

impl fmt::Display for LuConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPivot { index, .. } => write!(
                formatter,
                "LU upper diagonal contains a zero at index {index}"
            ),
        }
    }
}

impl Error for LuConversionError {}
