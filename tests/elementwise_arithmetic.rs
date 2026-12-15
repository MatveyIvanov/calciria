#![cfg(feature = "linalg")]

#[path = "fixtures/elementwise_arithmetic.rs"]
mod reference;

use calciria::error::{AllocationError, MatrixArithmeticError, VectorArithmeticError};
use calciria::{Matrix, Vector};

fn assert_scalar(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual:?}");
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual:?} != {expected:?}"
        );
    }
}

fn assert_vector(actual: &Vector, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, &value) in expected.iter().enumerate() {
        assert_scalar(actual[index], value);
    }
}

fn assert_matrix(actual: &Matrix, rows: usize, cols: usize, expected: &[f64]) {
    assert_eq!((actual.row_count(), actual.column_count()), (rows, cols));
    for (index, &value) in expected.iter().enumerate() {
        assert_scalar(actual[(index / cols, index % cols)], value);
    }
}

#[test]
fn finite_operations_match_independently_rounded_rational_references() {
    use reference::{COLS, ROWS};
    for case in reference::CASES {
        let left = Vector::from_vec(case.left.to_vec());
        let right = Vector::from_vec(case.right.to_vec());
        for (result, expected) in [
            (left.add(&right).unwrap(), &case.sum),
            (left.sub(&right).unwrap(), &case.difference),
            (left.scale(case.scalar).unwrap(), &case.scaled),
        ] {
            for index in 0..ROWS * COLS {
                assert_eq!(
                    result[index].to_bits(),
                    expected[index].to_bits(),
                    "{}: vector element {index}",
                    case.name
                );
            }
        }
        assert_vector(&left, &case.left);
        assert_vector(&right, &case.right);

        let left = Matrix::from_vec(ROWS, COLS, case.left.to_vec()).unwrap();
        let right = Matrix::from_vec(ROWS, COLS, case.right.to_vec()).unwrap();
        for (result, expected) in [
            (left.add(&right).unwrap(), &case.sum),
            (left.sub(&right).unwrap(), &case.difference),
            (left.scale(case.scalar).unwrap(), &case.scaled),
        ] {
            assert_eq!((result.row_count(), result.column_count()), (ROWS, COLS));
            for row in 0..ROWS {
                for col in 0..COLS {
                    assert_eq!(
                        result[(row, col)].to_bits(),
                        expected[row * COLS + col].to_bits(),
                        "{}: matrix ({row}, {col})",
                        case.name
                    );
                }
            }
        }
        assert_matrix(&left, ROWS, COLS, &case.left);
        assert_matrix(&right, ROWS, COLS, &case.right);
    }
}

fn check_both_containers(
    left: &[f64],
    right: &[f64],
    scalar: f64,
    sum: &[f64],
    difference: &[f64],
    scaled: &[f64],
) {
    let left_vector = Vector::from_vec(left.to_vec());
    let right_vector = Vector::from_vec(right.to_vec());
    assert_vector(&left_vector.add(&right_vector).unwrap(), sum);
    assert_vector(&left_vector.sub(&right_vector).unwrap(), difference);
    assert_vector(&left_vector.scale(scalar).unwrap(), scaled);
    let left_matrix = Matrix::from_vec(2, left.len() / 2, left.to_vec()).unwrap();
    let right_matrix = Matrix::from_vec(2, right.len() / 2, right.to_vec()).unwrap();
    assert_matrix(
        &left_matrix.add(&right_matrix).unwrap(),
        2,
        left.len() / 2,
        sum,
    );
    assert_matrix(
        &left_matrix.sub(&right_matrix).unwrap(),
        2,
        left.len() / 2,
        difference,
    );
    assert_matrix(
        &left_matrix.scale(scalar).unwrap(),
        2,
        left.len() / 2,
        scaled,
    );
    for (index, &value) in left.iter().enumerate() {
        assert_eq!(left_vector[index].to_bits(), value.to_bits());
        assert_eq!(
            left_matrix[(index / (left.len() / 2), index % (left.len() / 2))].to_bits(),
            value.to_bits()
        );
    }
    for (index, &value) in right.iter().enumerate() {
        assert_eq!(right_vector[index].to_bits(), value.to_bits());
        assert_eq!(
            right_matrix[(index / (right.len() / 2), index % (right.len() / 2))].to_bits(),
            value.to_bits()
        );
    }
}

#[test]
fn signed_zeros_follow_each_scalar_operation() {
    check_both_containers(
        &[0.0, -0.0, 0.0, -0.0],
        &[0.0, 0.0, -0.0, -0.0],
        -1.0,
        &[0.0, 0.0, 0.0, -0.0],
        &[0.0, -0.0, 0.0, 0.0],
        &[-0.0, 0.0, -0.0, 0.0],
    );
}

#[test]
fn nonfinite_values_produce_successful_ieee_results() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    check_both_containers(
        &[
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            nan,
            0.0,
            -0.0,
        ],
        &[f64::NEG_INFINITY, f64::INFINITY, 2.0, 1.0, -0.0, -0.0],
        0.0,
        &[f64::NAN, f64::NAN, f64::INFINITY, f64::NAN, 0.0, -0.0],
        &[
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            0.0,
            0.0,
        ],
        &[f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0.0, -0.0],
    );
}

#[test]
fn scaling_accepts_nonfinite_scalars_and_negative_zero() {
    let values = [1.0, -1.0, 0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY];
    for (scalar, expected) in [
        (
            f64::INFINITY,
            [
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ],
        ),
        (
            f64::NEG_INFINITY,
            [
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NAN,
                f64::NAN,
                f64::NEG_INFINITY,
                f64::INFINITY,
            ],
        ),
        (f64::NAN, [f64::NAN; 6]),
        (-0.0, [-0.0, 0.0, -0.0, 0.0, f64::NAN, f64::NAN]),
    ] {
        let vector = Vector::from_vec(values.to_vec());
        let matrix = Matrix::from_vec(2, 3, values.to_vec()).unwrap();
        let vector_result: Result<Vector, AllocationError> = vector.scale(scalar);
        let matrix_result: Result<Matrix, AllocationError> = matrix.scale(scalar);
        assert_vector(&vector_result.unwrap(), &expected);
        assert_matrix(&matrix_result.unwrap(), 2, 3, &expected);
    }
}

#[test]
fn overflow_is_a_successful_infinite_result() {
    let left = [f64::MAX, -f64::MAX];
    let negative = [-f64::MAX, f64::MAX];
    let expected = [f64::INFINITY, f64::NEG_INFINITY];
    let vector = Vector::from_vec(left.to_vec());
    assert_vector(&vector.add(&vector).unwrap(), &expected);
    assert_vector(
        &vector.sub(&Vector::from_vec(negative.to_vec())).unwrap(),
        &expected,
    );
    assert_vector(&vector.scale(2.0).unwrap(), &expected);
    let matrix = Matrix::from_vec(1, 2, left.to_vec()).unwrap();
    assert_matrix(&matrix.add(&matrix).unwrap(), 1, 2, &expected);
    assert_matrix(
        &matrix
            .sub(&Matrix::from_vec(1, 2, negative.to_vec()).unwrap())
            .unwrap(),
        1,
        2,
        &expected,
    );
    assert_matrix(&matrix.scale(2.0).unwrap(), 1, 2, &expected);
}

#[test]
fn subnormal_scaling_rounds_ties_and_preserves_zero_signs() {
    let values = [
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(3),
        -f64::from_bits(3),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
    ];
    let expected = [
        0.0,
        -0.0,
        f64::from_bits(2),
        -f64::from_bits(2),
        f64::from_bits(0x0008_0000_0000_0000),
        -f64::from_bits(0x0008_0000_0000_0000),
    ];
    assert_vector(
        &Vector::from_vec(values.to_vec()).scale(0.5).unwrap(),
        &expected,
    );
    assert_matrix(
        &Matrix::from_vec(2, 3, values.to_vec())
            .unwrap()
            .scale(0.5)
            .unwrap(),
        2,
        3,
        &expected,
    );
}

#[test]
fn add_and_sub_report_each_matrix_shape_mismatch() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for (left_rows, left_cols, right_rows, right_cols) in [
        (2, 3, 3, 2),
        (1, 2, 1, 3),
        (2, 1, 3, 1),
        (0, 3, 0, 4),
        (3, 0, 4, 0),
        (0, 3, 3, 0),
    ] {
        let left =
            Matrix::from_vec(left_rows, left_cols, vec![nan; left_rows * left_cols]).unwrap();
        let right =
            Matrix::from_vec(right_rows, right_cols, vec![nan; right_rows * right_cols]).unwrap();
        for operation in [Matrix::add, Matrix::sub] {
            match operation(&left, &right).unwrap_err() {
                MatrixArithmeticError::ShapeMismatch {
                    left_rows: a,
                    left_cols: b,
                    right_rows: c,
                    right_cols: d,
                } => {
                    assert_eq!((a, b, c, d), (left_rows, left_cols, right_rows, right_cols));
                }
                error => panic!("unexpected arithmetic error: {error}"),
            }
        }
        for row in 0..left_rows {
            for col in 0..left_cols {
                assert_eq!(left[(row, col)].to_bits(), nan.to_bits());
            }
        }
        for row in 0..right_rows {
            for col in 0..right_cols {
                assert_eq!(right[(row, col)].to_bits(), nan.to_bits());
            }
        }
    }
}

#[test]
fn add_and_sub_report_both_vector_lengths() {
    for (left_len, right_len) in [(0, 1), (2, 3), (3, 2), (1, 0)] {
        let left = Vector::from_vec(vec![f64::NAN; left_len]);
        let right = Vector::from_vec(vec![f64::NAN; right_len]);
        for operation in [Vector::add, Vector::sub] {
            match operation(&left, &right).unwrap_err() {
                VectorArithmeticError::LengthMismatch {
                    left_len: a,
                    right_len: b,
                } => assert_eq!((a, b), (left_len, right_len)),
                error => panic!("unexpected arithmetic error: {error}"),
            }
        }
    }
}

#[test]
fn empty_operations_preserve_all_dimensions() {
    let vector = Vector::<f64>::from_vec(vec![]);
    assert!(vector.add(&vector).unwrap().is_empty());
    assert!(vector.sub(&vector).unwrap().is_empty());
    for scalar in [f64::NAN, f64::INFINITY, -0.0, 1.0] {
        assert!(vector.scale(scalar).unwrap().is_empty());
    }
    for (rows, cols) in [(0, 0), (0, 3), (3, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let matrix = Matrix::<f64>::from_vec(rows, cols, vec![]).unwrap();
        for output in [
            matrix.add(&matrix).unwrap(),
            matrix.sub(&matrix).unwrap(),
            matrix.scale(f64::NAN).unwrap(),
        ] {
            assert!(output.is_empty());
            assert_eq!((output.row_count(), output.column_count()), (rows, cols));
        }
    }
}

#[test]
fn results_outlive_sources_and_can_be_changed_independently() {
    let mut vectors = {
        let mut left = Vector::from_vec(vec![1.0, 2.0]);
        let right = Vector::from_vec(vec![3.0, 4.0]);
        let mut results = [
            left.add(&right).unwrap(),
            left.sub(&right).unwrap(),
            left.scale(2.0).unwrap(),
        ];
        for result in &mut results {
            result[0] = 100.0;
        }
        assert_vector(&left, &[1.0, 2.0]);
        assert_vector(&right, &[3.0, 4.0]);
        left[1] = -100.0;
        results
    };
    for (result, last) in vectors.iter_mut().zip([6.0, -2.0, 4.0]) {
        assert_vector(result, &[100.0, last]);
        result[1] = 7.0;
    }
    let mut matrices = {
        let mut left = Matrix::from_vec(1, 2, vec![1.0, 2.0]).unwrap();
        let right = Matrix::from_vec(1, 2, vec![3.0, 4.0]).unwrap();
        let mut results = [
            left.add(&right).unwrap(),
            left.sub(&right).unwrap(),
            left.scale(2.0).unwrap(),
        ];
        for result in &mut results {
            result[(0, 0)] = 100.0;
        }
        assert_matrix(&left, 1, 2, &[1.0, 2.0]);
        assert_matrix(&right, 1, 2, &[3.0, 4.0]);
        left[(0, 1)] = -100.0;
        results
    };
    for (result, last) in matrices.iter_mut().zip([6.0, -2.0, 4.0]) {
        assert_matrix(result, 1, 2, &[100.0, last]);
        result[(0, 1)] = 7.0;
    }
}
