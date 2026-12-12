use crate::ComparisonTolerance;

pub(crate) fn scalar_eq(left: f64, right: f64, tolerance: ComparisonTolerance) -> bool {
    if left == right {
        return true;
    }
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    let difference = (left - right).abs();
    if !difference.is_finite() {
        return false;
    }
    if difference <= tolerance.absolute() {
        return true;
    }
    // Normalizing avoids rounding a subnormal relative threshold up to the difference.
    let scale = left.abs().max(right.abs());
    difference / scale <= tolerance.relative()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(left: f64, right: f64, absolute: f64, relative: f64) -> bool {
        scalar_eq(
            left,
            right,
            ComparisonTolerance::new(absolute, relative).unwrap(),
        )
    }

    #[test]
    fn zero_tolerances_follow_scalar_equality() {
        let values = [
            0.0,
            -0.0,
            f64::from_bits(1),
            1.0,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for left in values {
            for right in values {
                assert_eq!(
                    close(left, right, 0.0, 0.0),
                    left == right,
                    "{left:?}, {right:?}"
                );
            }
        }
    }

    #[test]
    fn special_values_do_not_use_finite_tolerances() {
        for (left, right) in [
            (f64::NAN, f64::NAN),
            (f64::NAN, 1.0),
            (f64::INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, f64::MAX),
        ] {
            assert!(!close(left, right, f64::MAX, 0.99));
            assert!(!close(right, left, f64::MAX, 0.99));
        }
        assert!(close(-0.0, 0.0, 0.0, 0.0));
        assert!(close(f64::INFINITY, f64::INFINITY, 0.0, 0.0));
        assert!(close(f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 0.0));
    }

    #[test]
    fn absolute_and_relative_boundaries_are_inclusive() {
        assert!(close(1.0, 1.25, 0.25, 0.0));
        assert!(!close(
            1.0,
            1.25,
            f64::from_bits(0.25_f64.to_bits() - 1),
            0.0
        ));
        assert!(close(1.0, 2.0, 0.0, 0.5));
        assert!(!close(1.0, 2.0, 0.0, f64::from_bits(0.5_f64.to_bits() - 1)));
        assert!(!close(1.0, f64::from_bits(1.0_f64.to_bits() + 1), 0.0, 0.0));
    }

    #[test]
    fn extremes_do_not_overflow_into_false_matches() {
        assert!(!close(
            f64::MAX,
            -f64::MAX,
            f64::MAX,
            f64::from_bits(1.0_f64.to_bits() - 1)
        ));
        assert!(close(f64::MAX / 2.0, -f64::MAX / 2.0, f64::MAX, 0.0));
        assert!(!close(0.0, f64::from_bits(1), 0.0, 0.75));
        assert!(close(0.0, f64::from_bits(1), f64::from_bits(1), 0.0));
    }

    #[test]
    fn rounded_difference_and_ratio_define_the_boundary() {
        let rounded_two_thirds = f64::from_bits(0x3fe5555555555555);
        assert!(close(1.0, 3.0, 0.0, rounded_two_thirds));
        assert!(!close(
            1.0,
            3.0,
            0.0,
            f64::from_bits(rounded_two_thirds.to_bits() - 1)
        ));
        assert!(close(1.0, -2.0_f64.powi(-54), 1.0, 0.0));
    }
}
