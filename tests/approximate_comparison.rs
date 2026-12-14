#![cfg(feature = "linalg")]

#[path = "fixtures/approximate_comparison.rs"]
mod reference;

use calciria::error::{MatrixComparisonError, VectorComparisonError};
use calciria::{ComparisonTolerance, Matrix, Vector};

fn assert_pair(a: f64, b: f64, tolerance: ComparisonTolerance, expected: bool, label: &str) {
    let left = Vector::from_vec(vec![7.0, a, 7.0]);
    let right = Vector::from_vec(vec![7.0, b, 7.0]);
    assert_eq!(
        left.approx_eq(&right, tolerance).unwrap(),
        expected,
        "{label}: vector"
    );
    assert_eq!(
        right.approx_eq(&left, tolerance).unwrap(),
        expected,
        "{label}: reversed vector"
    );

    let left = Matrix::from_vec(2, 3, vec![7.0, 7.0, a, 7.0, 7.0, 7.0]).unwrap();
    let right = Matrix::from_vec(2, 3, vec![7.0, 7.0, b, 7.0, 7.0, 7.0]).unwrap();
    assert_eq!(
        left.approx_eq(&right, tolerance).unwrap(),
        expected,
        "{label}: matrix"
    );
    assert_eq!(
        right.approx_eq(&left, tolerance).unwrap(),
        expected,
        "{label}: reversed matrix"
    );
}

#[test]
fn finite_comparisons_match_exact_rational_references_in_both_containers() {
    for case in reference::CASES {
        let tolerance = ComparisonTolerance::new(case.absolute, case.relative).unwrap();
        assert_pair(case.a, case.b, tolerance, case.expected, case.name);
    }
}

#[test]
fn division_uses_the_rounded_binary64_ratio_at_its_boundary() {
    // The nearest binary64 value to 2/3 is below the exact rational value.
    let rounded_ratio = f64::from_bits(0x3fe5_5555_5555_5555);
    let previous = f64::from_bits(rounded_ratio.to_bits() - 1);
    assert_pair(
        1.0,
        3.0,
        ComparisonTolerance::new(0.0, rounded_ratio).unwrap(),
        true,
        "rounded ratio",
    );
    assert_pair(
        1.0,
        3.0,
        ComparisonTolerance::new(0.0, previous).unwrap(),
        false,
        "below rounded ratio",
    );
}

#[test]
fn absolute_comparison_uses_the_rounded_binary64_difference() {
    // 1 + 2^-54 rounds to 1 before the absolute threshold is checked.
    let negative_quarter_ulp = -f64::from_bits(0x3c90_0000_0000_0000);
    assert_pair(
        1.0,
        negative_quarter_ulp,
        ComparisonTolerance::new(1.0, 0.0).unwrap(),
        true,
        "rounded difference",
    );
}

#[test]
fn special_values_follow_scalar_equality_rules() {
    let tolerance = ComparisonTolerance::new(f64::MAX, 0.5).unwrap();
    for (a, b, expected) in [
        (0.0, -0.0, true),
        (f64::INFINITY, f64::INFINITY, true),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, true),
        (f64::INFINITY, f64::NEG_INFINITY, false),
        (f64::INFINITY, f64::MAX, false),
        (f64::NEG_INFINITY, f64::MIN, false),
        (f64::NAN, f64::NAN, false),
        (f64::NAN, 0.0, false),
        (f64::NAN, f64::INFINITY, false),
    ] {
        assert_pair(a, b, tolerance, expected, "special value");
    }
    let zero = ComparisonTolerance::new(-0.0, -0.0).unwrap();
    assert_pair(-0.0, 0.0, zero, true, "signed zero tolerance");
    assert_pair(
        1.0,
        f64::from_bits(1.0_f64.to_bits() + 1),
        zero,
        false,
        "zero tolerances",
    );
}

#[test]
fn shape_checks_precede_element_comparisons() {
    let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
    let left = Vector::from_vec(vec![f64::NAN]);
    let right = Vector::from_vec(vec![f64::NAN, 1.0]);
    assert!(matches!(
        left.approx_eq(&right, tolerance),
        Err(VectorComparisonError::LengthMismatch {
            left_len: 1,
            right_len: 2
        })
    ));
    assert!(matches!(
        right.approx_eq(&left, tolerance),
        Err(VectorComparisonError::LengthMismatch {
            left_len: 2,
            right_len: 1
        })
    ));

    let left = Matrix::from_vec(2, 3, vec![f64::NAN; 6]).unwrap();
    let right = Matrix::from_vec(3, 2, vec![f64::NAN; 6]).unwrap();
    assert!(matches!(
        left.approx_eq(&right, tolerance),
        Err(MatrixComparisonError::ShapeMismatch {
            left_rows: 2,
            left_cols: 3,
            right_rows: 3,
            right_cols: 2
        })
    ));
    assert!(matches!(
        right.approx_eq(&left, tolerance),
        Err(MatrixComparisonError::ShapeMismatch {
            left_rows: 3,
            left_cols: 2,
            right_rows: 2,
            right_cols: 3
        })
    ));
}

#[test]
fn either_matrix_axis_can_make_shapes_incompatible() {
    let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
    for (left_rows, left_cols, right_rows, right_cols) in
        [(0, 3, 0, 4), (3, 0, 4, 0), (1, 2, 1, 3), (2, 1, 3, 1)]
    {
        let left =
            Matrix::from_vec(left_rows, left_cols, vec![0.0; left_rows * left_cols]).unwrap();
        let right =
            Matrix::from_vec(right_rows, right_cols, vec![0.0; right_rows * right_cols]).unwrap();
        match left.approx_eq(&right, tolerance).unwrap_err() {
            MatrixComparisonError::ShapeMismatch {
                left_rows: actual_left_rows,
                left_cols: actual_left_cols,
                right_rows: actual_right_rows,
                right_cols: actual_right_cols,
            } => assert_eq!(
                (
                    actual_left_rows,
                    actual_left_cols,
                    actual_right_rows,
                    actual_right_cols
                ),
                (left_rows, left_cols, right_rows, right_cols),
            ),
            error => panic!("unexpected comparison error: {error}"),
        }
    }
}

#[test]
fn empty_containers_require_matching_shapes() {
    let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
    let vector = Vector::<f64>::from_vec(vec![]);
    assert!(vector.approx_eq(&vector, tolerance).unwrap());
    assert!(
        vector
            .approx_eq(&Vector::from_vec(vec![0.0]), tolerance)
            .is_err()
    );

    for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let matrix = Matrix::<f64>::from_vec(rows, cols, vec![]).unwrap();
        assert!(matrix.approx_eq(&matrix, tolerance).unwrap());
    }
    let left = Matrix::<f64>::from_vec(0, 3, vec![]).unwrap();
    let right = Matrix::<f64>::from_vec(3, 0, vec![]).unwrap();
    assert!(matches!(
        left.approx_eq(&right, tolerance),
        Err(MatrixComparisonError::ShapeMismatch {
            left_rows: 0,
            left_cols: 3,
            right_rows: 3,
            right_cols: 0
        })
    ));
}

#[test]
fn every_element_must_pass_using_its_own_scale() {
    let tolerance = ComparisonTolerance::new(0.0, 0.125).unwrap();
    let left_values = [1.0e100, 8.0, 8.0, 8.0, 8.0, 8.0];
    for index in 1..left_values.len() {
        let mut right_values = left_values;
        right_values[index] = 4.0;
        let left = Vector::from_vec(left_values.to_vec());
        let right = Vector::from_vec(right_values.to_vec());
        assert!(
            !left.approx_eq(&right, tolerance).unwrap(),
            "vector index {index}"
        );
        let left = Matrix::from_vec(2, 3, left_values.to_vec()).unwrap();
        let right = Matrix::from_vec(2, 3, right_values.to_vec()).unwrap();
        assert!(
            !left.approx_eq(&right, tolerance).unwrap(),
            "matrix index {index}"
        );
    }
}

#[test]
fn comparison_preserves_elements_on_success_false_and_shape_error() {
    let bits = [
        0x8000_0000_0000_0000,
        0x7ff8_0000_0000_0042,
        0x7ff0_0000_0000_0000,
    ];
    let values: Vec<_> = bits.iter().copied().map(f64::from_bits).collect();
    let vector = Vector::from_vec(values.clone());
    let matrix = Matrix::from_vec(1, 3, values).unwrap();
    let tolerance = ComparisonTolerance::new(0.0, 0.0).unwrap();
    assert!(!vector.approx_eq(&vector, tolerance).unwrap());
    assert!(!matrix.approx_eq(&matrix, tolerance).unwrap());
    assert!(
        vector
            .approx_eq(&Vector::from_vec(vec![]), tolerance)
            .is_err()
    );
    assert!(
        matrix
            .approx_eq(&Matrix::from_vec(3, 1, vec![0.0; 3]).unwrap(), tolerance)
            .is_err()
    );
    for (index, expected) in bits.into_iter().enumerate() {
        assert_eq!(vector[index].to_bits(), expected);
        assert_eq!(matrix[(0, index)].to_bits(), expected);
    }

    let left = Vector::from_vec(vec![1.0]);
    let right = Vector::from_vec(vec![1.125]);
    assert!(
        left.approx_eq(&right, ComparisonTolerance::new(0.125, 0.0).unwrap())
            .unwrap()
    );
    assert_eq!(left[0], 1.0);
    assert_eq!(right[0], 1.125);
    assert_ne!(left, right);
}

#[test]
fn relative_comparison_is_invariant_under_exact_power_of_two_scaling() {
    let tolerance = ComparisonTolerance::new(0.0, 0.25).unwrap();
    for scale in [0.125, 1.0, 8.0, 1024.0] {
        assert_pair(6.0 * scale, 8.0 * scale, tolerance, true, "scaled boundary");
        assert_pair(
            5.0 * scale,
            8.0 * scale,
            tolerance,
            false,
            "scaled rejection",
        );
    }
}

#[test]
fn approximate_equality_is_not_transitive() {
    let tolerance = ComparisonTolerance::new(0.25, 0.0).unwrap();
    assert_pair(0.0, 0.25, tolerance, true, "first pair");
    assert_pair(0.25, 0.5, tolerance, true, "second pair");
    assert_pair(0.0, 0.5, tolerance, false, "endpoints");
}
