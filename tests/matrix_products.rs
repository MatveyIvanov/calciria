#![cfg(feature = "linalg")]

#[path = "fixtures/matrix_products.rs"]
mod reference;
mod support;

use calciria::error::{AllocationError, MatrixProductError, MatrixVectorProductError};
use calciria::{DotAccumulation, Matrix, Vector};
use std::error::Error;
use support::assert_error_within;

const MODES: [DotAccumulation; 2] = [DotAccumulation::Compensated, DotAccumulation::Uncompensated];

fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix {
    Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
}

fn assert_scalar(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual:?}");
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

fn assert_matrix(actual: &Matrix, rows: usize, cols: usize, expected: &[f64]) {
    assert_eq!((actual.row_count(), actual.column_count()), (rows, cols));
    assert_eq!(expected.len(), rows.checked_mul(cols).unwrap());
    for (index, &value) in expected.iter().enumerate() {
        assert_scalar(actual[(index / cols, index % cols)], value);
    }
}

fn assert_vector(actual: &Vector, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, &value) in expected.iter().enumerate() {
        assert_scalar(actual[index], value);
    }
}

fn assert_matrix_preserved(actual: &Matrix, rows: usize, cols: usize, expected: &[f64]) {
    assert_eq!((actual.row_count(), actual.column_count()), (rows, cols));
    for (index, &value) in expected.iter().enumerate() {
        assert_eq!(
            actual[(index / cols, index % cols)].to_bits(),
            value.to_bits()
        );
    }
}

fn assert_vector_preserved(actual: &Vector, expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, &value) in expected.iter().enumerate() {
        assert_eq!(actual[index].to_bits(), value.to_bits());
    }
}

#[test]
fn products_match_independent_rational_references_per_output() {
    for case in reference::CASES {
        let left = matrix(case.rows, case.inner, case.left);
        let right = matrix(case.inner, case.cols, case.right);
        for mode in MODES {
            let limits = match mode {
                DotAccumulation::Compensated => case.compensated_limits,
                DotAccumulation::Uncompensated => case.uncompensated_limits,
                _ => unreachable!(),
            };
            let result = left.matmul_using(&right, mode).unwrap();
            assert_eq!(
                (result.row_count(), result.column_count()),
                (case.rows, case.cols)
            );
            for col in 0..case.cols {
                let values: Vec<_> = (0..case.inner)
                    .map(|index| case.right[index * case.cols + col])
                    .collect();
                let vector = Vector::from_vec(values.clone());
                let matvec = left.matvec_using(&vector, mode).unwrap();
                assert_eq!(matvec.len(), case.rows);
                for row in 0..case.rows {
                    let index = row * case.cols + col;
                    for actual in [result[(row, col)], matvec[row]] {
                        assert!(actual.is_finite(), "{} at ({row}, {col})", case.name);
                        assert_error_within((actual - case.expected[index]).abs(), limits[index]);
                    }
                }
                assert_vector_preserved(&vector, &values);
            }
            assert_matrix_preserved(&left, case.rows, case.inner, case.left);
            assert_matrix_preserved(&right, case.inner, case.cols, case.right);
        }
    }
}

#[test]
fn default_wrappers_match_explicit_compensated_products() {
    for case in reference::CASES {
        let left = matrix(case.rows, case.inner, case.left);
        let right = matrix(case.inner, case.cols, case.right);
        let default = left.matmul(&right).unwrap();
        let explicit = left
            .matmul_using(&right, DotAccumulation::Compensated)
            .unwrap();
        for row in 0..case.rows {
            for col in 0..case.cols {
                assert_scalar(default[(row, col)], explicit[(row, col)]);
            }
        }
        let vector = Vector::from_vec((0..case.inner).map(|k| case.right[k * case.cols]).collect());
        let default = left.matvec(&vector).unwrap();
        let explicit = left
            .matvec_using(&vector, DotAccumulation::Compensated)
            .unwrap();
        for row in 0..case.rows {
            assert_scalar(default[row], explicit[row]);
        }
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0] {
        let left = matrix(1, 1, &[value]);
        let right = matrix(1, 1, &[1.0]);
        assert_scalar(
            left.matmul(&right).unwrap()[(0, 0)],
            left.matmul_using(&right, DotAccumulation::Compensated)
                .unwrap()[(0, 0)],
        );
        let vector = Vector::from_vec(vec![1.0]);
        assert_scalar(
            left.matvec(&vector).unwrap()[0],
            left.matvec_using(&vector, DotAccumulation::Compensated)
                .unwrap()[0],
        );
    }
}

#[test]
fn rectangular_products_cover_all_inner_lengths_and_strides_exactly() {
    // All products and partial sums are bounded dyadics, exact in every grouping.
    for inner in (0_usize..=17).chain([31, 32, 33]) {
        let row_factors = [1.0, -2.0, 3.0];
        let col_factors = [1.0, -1.0, 2.0, 4.0];
        let left_values: Vec<_> = row_factors
            .iter()
            .flat_map(|&scale| (1..=inner).map(move |k| scale * k as f64 / 4.0))
            .collect();
        let right_values: Vec<_> = (1..=inner)
            .flat_map(|k| col_factors.map(|scale| scale * (2 * k - 1) as f64 / 8.0))
            .collect();
        let left = matrix(3, inner, &left_values);
        let right = matrix(inner, 4, &right_values);
        let vector_values: Vec<_> = (1..=inner).map(|k| (2 * k - 1) as f64 / 8.0).collect();
        let vector = Vector::from_vec(vector_values.clone());
        let sum = inner * (inner + 1) / 2;
        let sum_of_squares = inner * (inner + 1) * (2 * inner + 1) / 6;
        let base = (2 * sum_of_squares - sum) as f64 / 32.0;
        for mode in MODES {
            let output = left.matmul_using(&right, mode).unwrap();
            let product_vector = left.matvec_using(&vector, mode).unwrap();
            assert_eq!((output.row_count(), output.column_count()), (3, 4));
            assert_eq!(product_vector.len(), 3);
            for (row, &row_factor) in row_factors.iter().enumerate() {
                assert_eq!(product_vector[row], row_factor * base, "inner={inner}");
                for (col, &col_factor) in col_factors.iter().enumerate() {
                    assert_eq!(
                        output[(row, col)],
                        row_factor * col_factor * base,
                        "inner={inner}"
                    );
                }
            }
        }
        assert_matrix_preserved(&left, 3, inner, &left_values);
        assert_matrix_preserved(&right, inner, 4, &right_values);
        assert_vector_preserved(&vector, &vector_values);
    }
}

#[test]
fn multiplication_is_order_sensitive() {
    let left = matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]);
    let right = matrix(2, 2, &[0.0, 1.0, -1.0, 0.0]);
    for mode in MODES {
        assert_matrix(
            &left.matmul_using(&right, mode).unwrap(),
            2,
            2,
            &[-2.0, 1.0, -4.0, 3.0],
        );
        assert_matrix(
            &right.matmul_using(&left, mode).unwrap(),
            2,
            2,
            &[3.0, 4.0, -1.0, -2.0],
        );
    }
}

#[test]
fn bounded_identity_basis_sign_and_power_of_two_properties_are_exact() {
    let values: Vec<_> = (0..15).map(|index| (index as f64 - 7.0) / 8.0).collect();
    let left = matrix(3, 5, &values);
    let right_identity = matrix(
        5,
        5,
        &(0..25)
            .map(|i| if i / 5 == i % 5 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>(),
    );
    let left_identity = matrix(3, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    for mode in MODES {
        assert_matrix(
            &left.matmul_using(&right_identity, mode).unwrap(),
            3,
            5,
            &values,
        );
        assert_matrix(
            &left_identity.matmul_using(&left, mode).unwrap(),
            3,
            5,
            &values,
        );
        for col in 0..5 {
            for scale in [1.0, -1.0, 8.0, 0.25] {
                let mut basis = vec![0.0; 5];
                basis[col] = scale;
                let output = left.matvec_using(&Vector::from_vec(basis), mode).unwrap();
                for row in 0..3 {
                    assert_eq!(output[row], scale * values[row * 5 + col]);
                }
            }
        }
    }
}

#[test]
fn incompatible_matrix_shapes_precede_empty_size_and_layout_checks() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for (lr, lc, rr, rc) in [
        (2, 3, 2, 3),
        (0, 2, 3, 0),
        (3, 0, 1, 0),
        (usize::MAX, 0, 1, 2),
        (usize::MAX, 0, 1, 1),
    ] {
        let left_values = vec![nan; lr * lc];
        let right_values = vec![f64::INFINITY; rr * rc];
        let left = matrix(lr, lc, &left_values);
        let right = matrix(rr, rc, &right_values);
        for mode in MODES {
            let error = left.matmul_using(&right, mode).unwrap_err();
            assert!(error.source().is_none());
            match error {
                MatrixProductError::ShapeMismatch {
                    left_rows,
                    left_cols,
                    right_rows,
                    right_cols,
                } => assert_eq!(
                    (left_rows, left_cols, right_rows, right_cols),
                    (lr, lc, rr, rc)
                ),
                other => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(matches!(
            left.matmul(&right),
            Err(MatrixProductError::ShapeMismatch { .. })
        ));
        assert_matrix_preserved(&left, lr, lc, &left_values);
        assert_matrix_preserved(&right, rr, rc, &right_values);
    }
}

#[test]
fn incompatible_vector_shapes_precede_empty_and_layout_checks() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    for (rows, cols, len) in [(2, 3, 2), (0, 3, 2), (3, 0, 1), (usize::MAX, 0, 1)] {
        let values = vec![nan; rows * cols];
        let vector_values = vec![f64::NEG_INFINITY; len];
        let left = matrix(rows, cols, &values);
        let vector = Vector::from_vec(vector_values.clone());
        for mode in MODES {
            let error = left.matvec_using(&vector, mode).unwrap_err();
            assert!(error.source().is_none());
            match error {
                MatrixVectorProductError::ShapeMismatch {
                    matrix_rows,
                    matrix_cols,
                    vector_len,
                } => assert_eq!((matrix_rows, matrix_cols, vector_len), (rows, cols, len)),
                other => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(matches!(
            left.matvec(&vector),
            Err(MatrixVectorProductError::ShapeMismatch { .. })
        ));
        assert_matrix_preserved(&left, rows, cols, &values);
        assert_vector_preserved(&vector, &vector_values);
    }
}

#[test]
fn output_dimension_overflow_is_reported_without_allocation() {
    let left = matrix(usize::MAX, 0, &[]);
    for cols in [2, usize::MAX] {
        let right = matrix(0, cols, &[]);
        for mode in MODES {
            let error = left.matmul_using(&right, mode).unwrap_err();
            assert!(error.source().is_none());
            match error {
                MatrixProductError::SizeOverflow {
                    rows,
                    cols: actual_cols,
                } => assert_eq!((rows, actual_cols), (usize::MAX, cols)),
                other => panic!("unexpected error: {other:?}"),
            }
        }
    }
}

fn assert_layout_source(error: &dyn Error, count: usize) {
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<AllocationError>()
        .unwrap();
    match source {
        AllocationError::BufferTooLarge {
            element_count,
            element_size,
        } => assert_eq!((*element_count, *element_size), (count, size_of::<f64>())),
        other => panic!("unexpected allocation error: {other:?}"),
    }
    assert!(source.source().is_none());
}

#[test]
fn output_layout_rejection_does_not_attempt_large_allocations() {
    let count = isize::MAX as usize / size_of::<f64>() + 1;
    for mode in MODES {
        for (rows, cols) in [(count, 1), (1, count)] {
            let error = matrix(rows, 0, &[])
                .matmul_using(&matrix(0, cols, &[]), mode)
                .unwrap_err();
            assert!(matches!(&error, MatrixProductError::Allocation { .. }));
            assert_layout_source(&error, count);
        }
        let error = matrix(count, 0, &[])
            .matvec_using(&Vector::from_vec(vec![]), mode)
            .unwrap_err();
        assert!(matches!(
            &error,
            MatrixVectorProductError::Allocation { .. }
        ));
        assert_layout_source(&error, count);
    }
}

#[test]
fn zero_output_shapes_preserve_extreme_axes_and_ignore_nonfinite_elements() {
    for mode in MODES {
        for (rows, inner, cols) in [
            (0, usize::MAX, 0),
            (usize::MAX, 0, 0),
            (0, 0, usize::MAX),
            (0, 3, 2),
            (2, 3, 0),
            (0, 0, 0),
        ] {
            let left = matrix(rows, inner, &vec![f64::NAN; rows * inner]);
            let right = matrix(inner, cols, &vec![f64::INFINITY; inner * cols]);
            let output = left.matmul_using(&right, mode).unwrap();
            assert_matrix(&output, rows, cols, &[]);
            assert!(output.is_empty());
        }
        let output = matrix(0, 3, &[])
            .matvec_using(&Vector::from_vec(vec![f64::NAN; 3]), mode)
            .unwrap();
        assert_vector(&output, &[]);
        assert!(output.is_empty());
    }
}

#[test]
fn empty_inner_dimension_and_signed_zero_products_return_positive_zeros() {
    for mode in MODES {
        assert_matrix(
            &matrix(3, 0, &[])
                .matmul_using(&matrix(0, 4, &[]), mode)
                .unwrap(),
            3,
            4,
            &[0.0; 12],
        );
        assert_vector(
            &matrix(3, 0, &[])
                .matvec_using(&Vector::from_vec(vec![]), mode)
                .unwrap(),
            &[0.0; 3],
        );
        let left = matrix(2, 3, &[-0.0; 6]);
        assert_matrix(
            &left.matmul_using(&matrix(3, 2, &[1.0; 6]), mode).unwrap(),
            2,
            2,
            &[0.0; 4],
        );
        assert_vector(
            &left
                .matvec_using(&Vector::from_vec(vec![1.0; 3]), mode)
                .unwrap(),
            &[0.0; 2],
        );
    }
    assert_matrix(
        &matrix(2, 0, &[]).matmul(&matrix(0, 3, &[])).unwrap(),
        2,
        3,
        &[0.0; 6],
    );
    assert_vector(
        &matrix(2, 0, &[]).matvec(&Vector::from_vec(vec![])).unwrap(),
        &[0.0; 2],
    );
}

#[test]
fn nonfinite_values_propagate_only_to_affected_outputs() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let left_values = [1.0, 2.0, f64::INFINITY, 0.0, nan, 3.0];
    let right_values = [1.0, -1.0, 0.0, 2.0, 3.0, 4.0];
    let left = matrix(3, 2, &left_values);
    let right = matrix(2, 3, &right_values);
    for mode in MODES {
        assert_matrix(
            &left.matmul_using(&right, mode).unwrap(),
            3,
            3,
            &[
                5.0,
                5.0,
                8.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        );
        assert_vector(
            &left
                .matvec_using(&Vector::from_vec(vec![1.0, 2.0]), mode)
                .unwrap(),
            &[5.0, f64::INFINITY, f64::NAN],
        );
        let right = matrix(2, 3, &[1.0, nan, f64::NEG_INFINITY, 2.0, 4.0, 0.0]);
        assert_matrix(
            &matrix(3, 2, &[1.0, 2.0, 3.0, 4.0, 0.0, 2.0])
                .matmul_using(&right, mode)
                .unwrap(),
            3,
            3,
            &[
                5.0,
                f64::NAN,
                f64::NEG_INFINITY,
                11.0,
                f64::NAN,
                f64::NEG_INFINITY,
                4.0,
                f64::NAN,
                f64::NAN,
            ],
        );
    }
    assert_matrix_preserved(&left, 3, 2, &left_values);
    assert_matrix_preserved(&right, 2, 3, &right_values);
}

#[test]
fn strided_nonfinite_terms_in_every_inner_position_are_not_skipped() {
    for index in 0..17 {
        for special in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut left_values = vec![1.0; 34];
            left_values[index] = special;
            let mut right_values = vec![1.0; 51];
            right_values[((index + 1) % 17) * 3 + 2] = f64::NAN;
            let left = matrix(2, 17, &left_values);
            let right = matrix(17, 3, &right_values);
            for mode in MODES {
                assert_matrix(
                    &left.matmul_using(&right, mode).unwrap(),
                    2,
                    3,
                    &[special, special, f64::NAN, 17.0, 17.0, f64::NAN],
                );
                assert_vector(
                    &left
                        .matvec_using(&Vector::from_vec(vec![1.0; 17]), mode)
                        .unwrap(),
                    &[special, 17.0],
                );
            }
            assert_matrix_preserved(&left, 2, 17, &left_values);
            assert_matrix_preserved(&right, 17, 3, &right_values);
        }
    }
}

#[test]
fn infinite_and_zero_products_keep_ieee_classifications() {
    for (left_values, right_values, expected) in [
        ([f64::INFINITY, f64::NEG_INFINITY], [1.0, 1.0], f64::NAN),
        ([f64::INFINITY, 1.0], [0.0, 1.0], f64::NAN),
        ([0.0, 1.0], [f64::INFINITY, 1.0], f64::NAN),
        ([f64::MAX, f64::MAX], [1.0, 1.0], f64::INFINITY),
        ([f64::MAX, 1.0], [2.0, 1.0], f64::INFINITY),
        ([f64::from_bits(1); 2], [0.5; 2], 0.0),
    ] {
        let left = matrix(1, 2, &left_values);
        let right = matrix(2, 1, &right_values);
        let vector = Vector::from_vec(right_values.to_vec());
        for mode in MODES {
            assert_scalar(left.matmul_using(&right, mode).unwrap()[(0, 0)], expected);
            assert_scalar(left.matvec_using(&vector, mode).unwrap()[0], expected);
        }
    }
}

#[test]
fn compensation_uses_ascending_inner_order_and_per_output_fallback() {
    let left = matrix(2, 3, &[1e308, 1e308, -1e308, 1e16, 1.0, -1e16]);
    let right = matrix(3, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    assert_matrix(
        &left.matmul(&right).unwrap(),
        2,
        2,
        &[f64::INFINITY, 1e308, 1.0, 1.0],
    );
    assert_vector(
        &left.matvec(&Vector::from_vec(vec![1.0; 3])).unwrap(),
        &[f64::INFINITY, 1.0],
    );
}

#[test]
fn separately_rounded_products_cannot_recover_the_exact_residual() {
    assert_eq!(
        reference::EXACT_PRODUCT_ROUNDING_RESULT,
        -2.0_f64.powi(-104)
    );
    let left = matrix(1, 2, &reference::PRODUCT_ROUNDING_LEFT);
    let right = matrix(2, 1, &reference::PRODUCT_ROUNDING_RIGHT);
    let vector = Vector::from_vec(reference::PRODUCT_ROUNDING_RIGHT.to_vec());
    for mode in MODES {
        assert_matrix(&left.matmul_using(&right, mode).unwrap(), 1, 1, &[0.0]);
        assert_vector(&left.matvec_using(&vector, mode).unwrap(), &[0.0]);
    }
}

#[test]
fn product_results_own_independent_storage_and_outlive_inputs() {
    for mode in MODES {
        let (output, output_vector) = {
            let mut left = matrix(2, 2, &[1.0, 2.0, 3.0, 4.0]);
            let mut right = matrix(2, 2, &[5.0, 6.0, 7.0, 8.0]);
            let mut vector = Vector::from_vec(vec![5.0, 7.0]);
            let mut output = left.matmul_using(&right, mode).unwrap();
            let mut output_vector = left.matvec_using(&vector, mode).unwrap();
            assert_matrix(&left, 2, 2, &[1.0, 2.0, 3.0, 4.0]);
            assert_matrix(&right, 2, 2, &[5.0, 6.0, 7.0, 8.0]);
            assert_vector(&vector, &[5.0, 7.0]);
            output[(0, 0)] = -19.0;
            output_vector[0] = -19.0;
            assert_eq!(left[(0, 0)], 1.0);
            assert_eq!(right[(0, 0)], 5.0);
            assert_eq!(vector[0], 5.0);
            left[(1, 1)] = 100.0;
            right[(1, 1)] = 200.0;
            vector[1] = 300.0;
            (output, output_vector)
        };
        assert_matrix(&output, 2, 2, &[-19.0, 22.0, 43.0, 50.0]);
        assert_vector(&output_vector, &[-19.0, 43.0]);
    }
}
