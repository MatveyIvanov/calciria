use crate::error::ToleranceError;

/// Validated absolute and relative tolerances for approximate comparison.
///
/// Requires the `linalg` feature. The absolute tolerance must be finite and
/// nonnegative; the relative tolerance must be finite and in `[0, 1)`.
/// Either sign of zero is accepted and preserved. Tolerances are explicit:
/// choose them for the precision and scale of the problem.
///
/// # Scalar comparison
///
/// For finite values, the mathematical rule is
/// `|a - b| <= max(absolute, relative * max(|a|, |b|))`.
/// Each element pair is evaluated in this order:
///
/// 1. If `a == b`, return true, including signed zeros and equal-sign infinities.
/// 2. If either remaining operand is non-finite, return false.
/// 3. Compute `difference = (a - b).abs()`. If it overflows to infinity,
///    return false.
/// 4. If `difference <= absolute`, return true.
/// 5. Return `difference / a.abs().max(b.abs()) <= relative`.
///
/// Subtraction and division use rounded `f64` arithmetic, with no extra epsilon.
/// Multiplying the relative tolerance by the scale can give a different result
/// at rounding boundaries, including for subnormal values. The evaluation
/// sequence above defines the comparison's numerical contract.
///
/// Zero tolerances give scalar `==` behavior. NaN never compares approximately
/// equal, even to itself. Approximate comparison is symmetric but need not be
/// transitive; it does not replace exact equality or define an equivalence
/// relation for hashing.
///
/// # Examples
///
/// Create a new checked value to change the tolerances.
///
/// ```
/// use calciria::ComparisonTolerance;
///
/// let tolerance = ComparisonTolerance::new(1.0e-12, 1.0e-8)?;
/// let copy = tolerance;
/// assert_eq!(copy.absolute(), 1.0e-12);
/// assert_eq!(tolerance.relative(), 1.0e-8);
/// # Ok::<(), calciria::error::ToleranceError>(())
/// ```
///
/// Private fields prevent bypassing validation.
///
/// ```compile_fail,E0451
/// use calciria::ComparisonTolerance;
///
/// let tolerance = ComparisonTolerance { absolute: -1.0, relative: 0.0 };
/// ```
///
/// Tolerances cannot be mutated directly.
///
/// ```compile_fail,E0616
/// use calciria::ComparisonTolerance;
///
/// let mut tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
/// tolerance.relative = 2.0;
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ComparisonTolerance {
    absolute: f64,
    relative: f64,
}

impl ComparisonTolerance {
    /// Validates explicit absolute and relative tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`ToleranceError::InvalidAbsolute`] if `absolute` is negative or
    /// non-finite. Otherwise returns [`ToleranceError::InvalidRelative`] if
    /// `relative` is non-finite or outside `[0, 1)`. Absolute validation comes
    /// first when both arguments are invalid.
    pub fn new(absolute: f64, relative: f64) -> Result<Self, ToleranceError> {
        if !absolute.is_finite() || absolute < 0.0 {
            return Err(ToleranceError::InvalidAbsolute { value: absolute });
        }
        if !relative.is_finite() || !(0.0..1.0).contains(&relative) {
            return Err(ToleranceError::InvalidRelative { value: relative });
        }
        Ok(Self { absolute, relative })
    }

    /// Returns the absolute tolerance, preserving the supplied sign of zero.
    pub fn absolute(&self) -> f64 {
        self.absolute
    }

    /// Returns the relative tolerance, preserving the supplied sign of zero.
    pub fn relative(&self) -> f64 {
        self.relative
    }
}

#[cfg(test)]
mod tests {
    use super::ComparisonTolerance;
    use crate::error::ToleranceError;

    #[test]
    fn accepts_domain_boundaries_and_preserves_values() {
        let smallest_positive = f64::from_bits(1);
        let below_one = f64::from_bits(1.0_f64.to_bits() - 1);
        for (absolute, relative) in [
            (0.0, 0.0),
            (-0.0, -0.0),
            (smallest_positive, smallest_positive),
            (f64::MAX, below_one),
            (1.0e-12, 1.0e-8),
        ] {
            let tolerance = ComparisonTolerance::new(absolute, relative).unwrap();
            assert_eq!(tolerance.absolute().to_bits(), absolute.to_bits());
            assert_eq!(tolerance.relative().to_bits(), relative.to_bits());
        }
    }

    #[test]
    fn tolerance_is_copyable() {
        fn require_copy<T: Copy>() {}
        require_copy::<ComparisonTolerance>();
        let tolerance = ComparisonTolerance::new(0.25, 0.5).unwrap();
        let copy = tolerance;
        assert_eq!(copy.absolute(), tolerance.absolute());
        assert_eq!(copy.relative(), tolerance.relative());
    }

    #[test]
    fn rejects_invalid_absolute_with_original_value() {
        for value in [
            -f64::from_bits(1),
            -1.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            let error = ComparisonTolerance::new(value, 0.0).unwrap_err();
            match error {
                ToleranceError::InvalidAbsolute { value: actual } => {
                    assert_eq!(actual.to_bits(), value.to_bits());
                }
                _ => panic!("expected an absolute tolerance error"),
            }
        }
    }

    #[test]
    fn rejects_invalid_relative_with_original_value() {
        for value in [
            -f64::from_bits(1),
            -1.0,
            1.0,
            2.0,
            f64::MAX,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            let error = ComparisonTolerance::new(0.0, value).unwrap_err();
            match error {
                ToleranceError::InvalidRelative { value: actual } => {
                    assert_eq!(actual.to_bits(), value.to_bits());
                }
                _ => panic!("expected a relative tolerance error"),
            }
        }
    }

    #[test]
    fn validates_absolute_before_relative() {
        assert!(matches!(
            ComparisonTolerance::new(-1.0, f64::NAN),
            Err(ToleranceError::InvalidAbsolute { value: -1.0 })
        ));
    }
}
