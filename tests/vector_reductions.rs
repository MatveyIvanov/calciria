#![cfg(feature = "linalg")]

mod support;

#[path = "fixtures/vector_reductions.rs"]
mod reference;

use calciria::error::VectorDotProductError;
use calciria::{DotAccumulation, NormAlgorithm, Vector};
use support::assert_error_within;

fn assert_unchanged(vector: &Vector, values: &[f64]) {
    assert_eq!(vector.len(), values.len());
    for (index, value) in values.iter().enumerate() {
        assert_eq!(vector[index].to_bits(), value.to_bits(), "element {index}");
    }
}

#[test]
fn dot_matches_exact_rational_references_with_case_specific_bounds() {
    for case in reference::DOT_CASES {
        let left = Vector::from_vec(case.left.to_vec());
        let right = Vector::from_vec(case.right.to_vec());
        let result = left.dot(&right).unwrap();
        assert!(result.is_finite(), "{}: non-finite result", case.name);
        assert_error_within((result - case.expected).abs(), case.absolute_error_limit);
        assert_eq!(result, right.dot(&left).unwrap(), "{}: symmetry", case.name);
        assert_unchanged(&left, case.left);
        assert_unchanged(&right, case.right);
    }
}

#[test]
fn norm_matches_certified_references_with_case_specific_bounds() {
    for case in reference::NORM_CASES {
        let values = Vector::from_vec(case.values.to_vec());
        let result: f64 = values.norm_l2();
        assert!(
            result.is_finite() && result > 0.0,
            "{}: expected a finite positive norm",
            case.name
        );
        if case.relative_error_limit > 0.0 {
            assert_error_within(
                (result / case.expected - 1.0).abs(),
                case.relative_error_limit,
            );
        } else {
            assert_error_within((result - case.expected).abs(), case.absolute_error_limit);
        }
        assert_unchanged(&values, case.values);
    }
}

#[test]
fn compensated_summation_does_not_repair_rounded_products() {
    let left = Vector::from_vec(reference::PRODUCT_ROUNDING_LEFT.to_vec());
    let right = Vector::from_vec(reference::PRODUCT_ROUNDING_RIGHT.to_vec());
    let exact = reference::EXACT_PRODUCT_ROUNDING_DOT;
    assert_eq!(exact, -2.0_f64.powi(-104));
    let result = left.dot(&right).unwrap();
    assert_eq!(result.to_bits(), 0.0_f64.to_bits());
    assert_eq!((result - exact).abs(), exact.abs());
}

#[test]
fn underflowed_products_are_not_recovered_by_compensation() {
    let minimum = f64::from_bits(1);
    let left = Vector::from_vec(vec![minimum, minimum]);
    let right = Vector::from_vec(vec![0.5, 0.5]);
    // Each product rounds to zero although the exact sum is one minimum subnormal.
    assert_eq!(left.dot(&right).unwrap().to_bits(), 0.0_f64.to_bits());
}

#[test]
fn dot_uses_infinite_and_nan_products_without_compensation_artifacts() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for (left, right, expected) in [
        (
            vec![f64::INFINITY, f64::INFINITY],
            vec![1.0, 2.0],
            f64::INFINITY,
        ),
        (
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![1.0, 2.0],
            f64::NEG_INFINITY,
        ),
        (vec![1.0, f64::INFINITY, 2.0], vec![1.0; 3], f64::INFINITY),
        (
            vec![f64::INFINITY, f64::NEG_INFINITY],
            vec![1.0; 2],
            f64::NAN,
        ),
        (vec![f64::INFINITY], vec![0.0], f64::NAN),
        (vec![nan, 1.0], vec![1.0, f64::INFINITY], f64::NAN),
        (vec![1.0, nan], vec![1.0; 2], f64::NAN),
    ] {
        let actual = Vector::from_vec(left)
            .dot(&Vector::from_vec(right))
            .unwrap();
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn dot_overflow_falls_back_to_ordered_scalar_summation() {
    let ones = Vector::from_vec(vec![1.0; 3]);
    let overflow_first = Vector::from_vec(vec![1.0e308, 1.0e308, -1.0e308]);
    let cancellation_first = Vector::from_vec(vec![1.0e308, -1.0e308, 1.0e308]);
    assert_eq!(overflow_first.dot(&ones).unwrap(), f64::INFINITY);
    assert_eq!(cancellation_first.dot(&ones).unwrap(), 1.0e308);
    let product_overflow = Vector::from_vec(vec![f64::MAX, 1.0, -f64::MAX]);
    assert!(
        product_overflow
            .dot(&Vector::from_vec(vec![2.0, 1.0, 2.0]))
            .unwrap()
            .is_nan()
    );
}

#[test]
fn incompatible_dot_lengths_return_both_dimensions_before_special_values() {
    for (left_len, right_len) in [(0, 1), (1, 0), (2, 3), (3, 2)] {
        let left = Vector::from_vec(vec![f64::NAN; left_len]);
        let right = Vector::from_vec(vec![f64::INFINITY; right_len]);
        match left.dot(&right).unwrap_err() {
            VectorDotProductError::LengthMismatch {
                left_len: actual_left,
                right_len: actual_right,
            } => {
                assert_eq!((actual_left, actual_right), (left_len, right_len));
            }
            error => panic!("unexpected dot product error: {error}"),
        }
    }
}

#[test]
fn empty_reductions_and_all_zero_norms_are_positive_zero() {
    let empty = Vector::<f64>::from_vec(vec![]);
    assert_eq!(empty.dot(&empty).unwrap().to_bits(), 0.0_f64.to_bits());
    assert_eq!(empty.norm_l2().to_bits(), 0.0_f64.to_bits());
    for values in [vec![0.0], vec![-0.0], vec![-0.0, 0.0, -0.0]] {
        assert_eq!(
            Vector::from_vec(values).norm_l2().to_bits(),
            0.0_f64.to_bits()
        );
    }
}

#[test]
fn norm_prioritizes_nan_over_infinity_in_every_position() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for values in [
        vec![nan, f64::INFINITY, 1.0],
        vec![f64::INFINITY, nan, 1.0],
        vec![f64::INFINITY, 1.0, nan],
        vec![nan, f64::NEG_INFINITY, 0.0],
        vec![f64::NEG_INFINITY, 0.0, nan],
    ] {
        let vector = Vector::from_vec(values.clone());
        assert!(vector.norm_l2().is_nan());
        assert_unchanged(&vector, &values);
    }
    for values in [
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
        vec![1.0, f64::NEG_INFINITY, f64::INFINITY],
    ] {
        assert_eq!(Vector::from_vec(values).norm_l2(), f64::INFINITY);
    }
}

#[test]
fn norm_allows_a_true_result_outside_the_finite_range() {
    assert_eq!(
        Vector::from_vec(vec![f64::MAX, f64::MAX]).norm_l2(),
        f64::INFINITY
    );
}

#[test]
fn bounded_reductions_respect_sign_and_power_of_two_scaling() {
    let values = [1.0, -2.0, 3.0];
    let original = Vector::from_vec(values.to_vec()).norm_l2();
    for signs in 0..8 {
        let changed: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                if signs & (1 << index) == 0 {
                    *value
                } else {
                    -*value
                }
            })
            .collect();
        assert_eq!(Vector::from_vec(changed).norm_l2(), original);
    }
    for exponent in [-500, -2, 0, 2, 500] {
        let factor = 2.0_f64.powi(exponent);
        assert_eq!(
            Vector::from_vec(vec![3.0 * factor, 4.0 * factor]).norm_l2(),
            5.0 * factor
        );
        let left = Vector::from_vec(vec![factor, 2.0 * factor, 3.0 * factor]);
        let right = Vector::from_vec(vec![4.0, 5.0, 6.0]);
        assert_eq!(left.dot(&right).unwrap(), 32.0 * factor);
    }
}

#[test]
fn reductions_preserve_special_inputs_on_success_and_error() {
    let values = [1.0e308, f64::from_bits(0x7ff8_0000_0000_0042), -0.0];
    let right_values = [1.0, f64::NEG_INFINITY, 2.0];
    let left = Vector::from_vec(values.to_vec());
    let right = Vector::from_vec(right_values.to_vec());
    assert!(left.dot(&right).unwrap().is_nan());
    assert!(left.norm_l2().is_nan());
    assert!(left.dot(&Vector::from_vec(vec![])).is_err());
    assert_unchanged(&left, &values);
    assert_unchanged(&right, &right_values);
}

fn assert_same_scalar(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn default_wrappers_match_explicit_default_algorithms() {
    for case in reference::DOT_CASES {
        let left = Vector::from_vec(case.left.to_vec());
        let right = Vector::from_vec(case.right.to_vec());
        assert_same_scalar(
            left.dot(&right).unwrap(),
            left.dot_using(&right, DotAccumulation::Compensated)
                .unwrap(),
        );
    }
    for case in reference::NORM_CASES {
        let vector = Vector::from_vec(case.values.to_vec());
        assert_same_scalar(
            vector.norm_l2(),
            vector.norm_l2_using(NormAlgorithm::Scaled),
        );
    }
    for values in [
        vec![],
        vec![-0.0, 0.0],
        vec![f64::INFINITY, f64::NEG_INFINITY],
        vec![f64::from_bits(0x7ff8_0000_0000_0042), f64::INFINITY],
        vec![f64::MAX, f64::MAX],
    ] {
        let ones = Vector::from_vec(vec![1.0; values.len()]);
        let vector = Vector::from_vec(values);
        assert_same_scalar(
            vector.dot(&ones).unwrap(),
            vector
                .dot_using(&ones, DotAccumulation::Compensated)
                .unwrap(),
        );
        assert_same_scalar(
            vector.norm_l2(),
            vector.norm_l2_using(NormAlgorithm::Scaled),
        );
    }
}

#[test]
fn uncompensated_dot_satisfies_grouping_independent_mathematical_bounds() {
    assert_eq!(
        reference::DOT_CASES.len(),
        reference::UNCOMPENSATED_DOT_ABSOLUTE_ERROR_LIMITS.len()
    );
    for (case, &limit) in reference::DOT_CASES
        .iter()
        .zip(reference::UNCOMPENSATED_DOT_ABSOLUTE_ERROR_LIMITS)
    {
        let left = Vector::from_vec(case.left.to_vec());
        let right = Vector::from_vec(case.right.to_vec());
        let result = left
            .dot_using(&right, DotAccumulation::Uncompensated)
            .unwrap();
        assert!(result.is_finite(), "{}: non-finite result", case.name);
        assert_error_within((result - case.expected).abs(), limit);
        assert_unchanged(&left, case.left);
        assert_unchanged(&right, case.right);
    }
}

#[test]
fn uncompensated_dot_includes_every_element_for_bounded_lengths() {
    // Products and partial sums are multiples of 1/32 with numerators below 2^15.
    for len in (0_usize..=17).chain([31, 32, 33]) {
        let left_values: Vec<_> = (1..=len).map(|k| k as f64 / 4.0).collect();
        let right_values: Vec<_> = (1..=len).map(|k| (2 * k - 1) as f64 / 8.0).collect();
        let sum = len * (len + 1) / 2;
        let sum_of_squares = len * (len + 1) * (2 * len + 1) / 6;
        let expected = (2 * sum_of_squares - sum) as f64 / 32.0;
        let right = Vector::from_vec(right_values.clone());
        for sign in [1.0, -1.0] {
            let signed_left: Vec<_> = left_values.iter().map(|value| sign * value).collect();
            let left = Vector::from_vec(signed_left.clone());
            let actual = left
                .dot_using(&right, DotAccumulation::Uncompensated)
                .unwrap();
            assert_eq!(actual, sign * expected, "length {len}, sign {sign}");
            assert_unchanged(&left, &signed_left);
            assert_unchanged(&right, &right_values);
        }
    }
}

#[test]
fn unscaled_norm_includes_every_exact_square_for_bounded_lengths() {
    // Every square and partial sum is exact at these lengths; only sqrt rounds.
    for case in reference::BOUNDED_NORM_CASES {
        let values: Vec<_> = (1..=case.len)
            .map(|k| {
                let value = k as f64 / 4.0;
                if k % 2 == 0 { value } else { -value }
            })
            .collect();
        let vector = Vector::from_vec(values.clone());
        assert_eq!(
            vector.norm_l2_using(NormAlgorithm::Unscaled).to_bits(),
            case.expected.to_bits(),
            "length {}",
            case.len,
        );
        assert_unchanged(&vector, &values);
    }
}

#[test]
fn unscaled_norm_matches_ordinary_certified_references() {
    for case in reference::NORM_CASES.iter().filter(|case| {
        matches!(
            case.name,
            "three_four_five" | "unit_pair" | "small_contributions"
        )
    }) {
        let vector = Vector::from_vec(case.values.to_vec());
        let result = vector.norm_l2_using(NormAlgorithm::Unscaled);
        assert!(result.is_finite() && result > 0.0, "{}", case.name);
        if case.relative_error_limit > 0.0 {
            assert_error_within(
                (result / case.expected - 1.0).abs(),
                case.relative_error_limit,
            );
        } else {
            assert_error_within((result - case.expected).abs(), case.absolute_error_limit);
        }
    }
}

#[test]
fn unscaled_norm_exposes_direct_square_range_limits() {
    for case in reference::NORM_CASES {
        let expected_unscaled = match case.name {
            "huge_equal_pair" | "single_maximum" => f64::INFINITY,
            "tiny_equal_pair" | "minimum_subnormal_pair" | "subnormal_three_four_five" => 0.0,
            _ => continue,
        };
        let vector = Vector::from_vec(case.values.to_vec());
        let scaled = vector.norm_l2_using(NormAlgorithm::Scaled);
        assert!(scaled.is_finite() && scaled > 0.0, "{}", case.name);
        assert_same_scalar(
            vector.norm_l2_using(NormAlgorithm::Unscaled),
            expected_unscaled,
        );
    }
    let overflowing_norm = Vector::from_vec(vec![f64::MAX; 2]);
    for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
        assert_eq!(overflowing_norm.norm_l2_using(algorithm), f64::INFINITY);
    }
}

#[test]
fn both_dot_modes_check_lengths_and_preserve_inputs() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
        for (left_len, right_len) in [(0, 1), (1, 0), (16, 17), (17, 16)] {
            let left_values = vec![nan; left_len];
            let right_values = vec![f64::INFINITY; right_len];
            let left = Vector::from_vec(left_values.clone());
            let right = Vector::from_vec(right_values.clone());
            match left.dot_using(&right, accumulation).unwrap_err() {
                VectorDotProductError::LengthMismatch {
                    left_len: actual_left,
                    right_len: actual_right,
                } => {
                    assert_eq!((actual_left, actual_right), (left_len, right_len));
                }
                error => panic!("unexpected dot product error: {error}"),
            }
            assert_unchanged(&left, &left_values);
            assert_unchanged(&right, &right_values);
        }
    }
}

#[test]
fn both_dot_modes_handle_special_values_in_every_position() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
        for index in 0..17 {
            for (special, expected) in [
                (nan, f64::NAN),
                (f64::INFINITY, f64::INFINITY),
                (f64::NEG_INFINITY, f64::NEG_INFINITY),
            ] {
                let mut values = vec![1.0; 17];
                values[index] = special;
                let left = Vector::from_vec(values.clone());
                let right = Vector::from_vec(vec![1.0; 17]);
                assert_same_scalar(left.dot_using(&right, accumulation).unwrap(), expected);
                assert_unchanged(&left, &values);
            }
            let mut values = vec![1.0; 17];
            values[index] = f64::INFINITY;
            let other = if index == 0 { 1 } else { 0 };
            values[other] = f64::NEG_INFINITY;
            assert!(
                Vector::from_vec(values)
                    .dot_using(&Vector::from_vec(vec![1.0; 17]), accumulation)
                    .unwrap()
                    .is_nan()
            );
            let mut left = vec![1.0; 17];
            let mut right = vec![1.0; 17];
            left[index] = f64::INFINITY;
            right[index] = 0.0;
            assert!(
                Vector::from_vec(left)
                    .dot_using(&Vector::from_vec(right), accumulation)
                    .unwrap()
                    .is_nan()
            );
        }
    }
}

#[test]
fn both_norm_modes_prioritize_nan_in_every_position() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
        for index in 0..17 {
            let mut values = vec![1.0; 17];
            values[index] = nan;
            values[if index == 0 { 1 } else { 0 }] = f64::NEG_INFINITY;
            let vector = Vector::from_vec(values.clone());
            assert!(vector.norm_l2_using(algorithm).is_nan());
            assert_unchanged(&vector, &values);
            let mut values = vec![1.0; 17];
            values[index] = f64::NEG_INFINITY;
            assert_eq!(
                Vector::from_vec(values).norm_l2_using(algorithm),
                f64::INFINITY
            );
        }
    }
}

#[test]
fn all_modes_preserve_positive_zero_for_empty_reductions() {
    let empty = Vector::<f64>::from_vec(vec![]);
    for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
        assert_eq!(
            empty.dot_using(&empty, accumulation).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
    }
    for algorithm in [NormAlgorithm::Scaled, NormAlgorithm::Unscaled] {
        assert_eq!(empty.norm_l2_using(algorithm).to_bits(), 0.0_f64.to_bits());
        let zeros = Vector::from_vec(vec![-0.0; 17]);
        assert_eq!(zeros.norm_l2_using(algorithm).to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn both_dot_modes_use_separately_rounded_products() {
    let left = Vector::from_vec(reference::PRODUCT_ROUNDING_LEFT.to_vec());
    let right = Vector::from_vec(reference::PRODUCT_ROUNDING_RIGHT.to_vec());
    let underflow_left = Vector::from_vec(vec![f64::from_bits(1); 17]);
    let underflow_right = Vector::from_vec(vec![0.5; 17]);
    for accumulation in [DotAccumulation::Compensated, DotAccumulation::Uncompensated] {
        assert_eq!(
            left.dot_using(&right, accumulation).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            underflow_left
                .dot_using(&underflow_right, accumulation)
                .unwrap()
                .to_bits(),
            0.0_f64.to_bits()
        );
    }
}
