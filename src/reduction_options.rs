/// Accumulation strategy for dot products and matrix products.
///
/// Used by [`Vector::dot_using`](crate::Vector::dot_using),
/// [`Matrix::matmul_using`](crate::Matrix::matmul_using), and
/// [`Matrix::matvec_using`](crate::Matrix::matvec_using).
///
/// Requires `linalg`. The default is [`Compensated`](Self::Compensated).
/// Algorithm choice does not change shape validation or allocation behavior.
///
/// ```
/// use calciria::DotAccumulation;
/// let mode = DotAccumulation::default();
/// match mode {
///     DotAccumulation::Compensated => {},
///     DotAccumulation::Uncompensated => panic!("unexpected default"),
///     _ => panic!("unknown accumulation strategy"),
/// }
/// ```
///
/// Downstream matches must allow additional strategies.
///
/// ```compile_fail,E0004
/// use calciria::DotAccumulation;
/// match DotAccumulation::Compensated {
///     DotAccumulation::Compensated => {},
///     DotAccumulation::Uncompensated => {},
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum DotAccumulation {
    /// Neumaier compensation of separately rounded products, with scalar fallback
    /// after a non-finite intermediate value.
    #[default]
    Compensated,
    /// Ordinary products and accumulation without a correction term. Grouping
    /// may differ from sequential summation; cancellation and range limits remain.
    Uncompensated,
}

/// Evaluation strategy for [`Vector::norm_l2_using`](crate::Vector::norm_l2_using).
///
/// Requires `linalg`. The default is [`Scaled`](Self::Scaled).
/// Both strategies return a nonnegative scalar or NaN without allocating storage.
///
/// ```
/// use calciria::NormAlgorithm;
/// let algorithm = NormAlgorithm::default();
/// match algorithm {
///     NormAlgorithm::Scaled => {},
///     NormAlgorithm::Unscaled => panic!("unexpected default"),
///     _ => panic!("unknown norm algorithm"),
/// }
/// ```
///
/// Downstream matches must allow additional algorithms.
///
/// ```compile_fail,E0004
/// use calciria::NormAlgorithm;
/// match NormAlgorithm::Scaled {
///     NormAlgorithm::Scaled => {},
///     NormAlgorithm::Unscaled => {},
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum NormAlgorithm {
    /// Running-scale accumulation avoids directly squaring original magnitudes.
    #[default]
    Scaled,
    /// Square elements directly, accumulate without compensation, and take the
    /// square root. Intermediate range loss can destroy a representable norm.
    Unscaled,
}

#[cfg(test)]
mod tests {
    use super::{DotAccumulation, NormAlgorithm};

    #[test]
    fn dot_default_selects_compensation() {
        assert_eq!(DotAccumulation::default(), DotAccumulation::Compensated);
    }

    #[test]
    fn norm_default_selects_scaling() {
        assert_eq!(NormAlgorithm::default(), NormAlgorithm::Scaled);
    }
}
