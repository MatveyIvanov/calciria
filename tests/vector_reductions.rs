#![cfg(feature = "linalg")]

mod support;

#[path = "fixtures/vector_reductions.rs"]
mod reference;

use calciria::Vector;
use calciria::error::VectorDotProductError;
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
