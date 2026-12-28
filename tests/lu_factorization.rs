#![cfg(feature = "linalg")]

// The shared systems also contain solve references, which are not used by LU tests.
#[allow(dead_code)]
#[path = "fixtures/linear_systems.rs"]
mod reference;

use calciria::error::{AllocationError, LuConversionError, LuError, LuStage};
use calciria::{AnyPivots, Lu, Matrix, NonZeroPivots};
use std::error::Error;

fn matrix(rows: usize, cols: usize, values: &[f64]) -> Matrix {
    Matrix::from_vec(rows, cols, values.to_vec()).unwrap()
}

fn bits(matrix: &Matrix) -> Vec<u64> {
    let cols = matrix.column_count();
    (0..matrix.row_count() * cols)
        .map(|index| matrix[(index / cols, index % cols)].to_bits())
        .collect()
}

fn assert_preserved(actual: &Matrix, rows: usize, cols: usize, expected: &[f64]) {
    assert_eq!((actual.row_count(), actual.column_count()), (rows, cols));
    assert_eq!(
        bits(actual),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

fn assert_factors<S>(lu: &Lu<S>, n: usize, lower: &[f64], upper: &[f64], permutation: &[usize]) {
    assert_eq!(lu.dimension(), n);
    let l = lu.lower().unwrap();
    let u = lu.upper().unwrap();
    assert_eq!((l.row_count(), l.column_count()), (n, n));
    assert_eq!((u.row_count(), u.column_count()), (n, n));
    for row in 0..n {
        for col in 0..n {
            // These analytical references are exactly representable dyadics.
            assert_eq!(l[(row, col)], lower[row * n + col], "L[{row},{col}]");
            assert_eq!(u[(row, col)], upper[row * n + col], "U[{row},{col}]");
            if row == col {
                assert_eq!(l[(row, col)], 1.0);
            } else if row < col {
                assert_eq!(l[(row, col)].to_bits(), 0);
            } else {
                assert_eq!(u[(row, col)].to_bits(), 0);
            }
        }
    }
    let mut actual = lu.permutation();
    for (index, &expected) in permutation.iter().enumerate() {
        assert_eq!(actual.len(), n - index);
        assert_eq!(actual.next(), Some(expected));
    }
    assert_eq!(actual.len(), 0);
    assert_eq!(actual.next(), None);
    let mut sorted = permutation.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>());
}

fn assert_exact_reconstruction<S>(source: &Matrix, lu: &Lu<S>) {
    let lower = lu.lower().unwrap();
    let upper = lu.upper().unwrap();
    for (row, source_row) in lu.permutation().enumerate() {
        for col in 0..lu.dimension() {
            let mut product = 0.0;
            for k in 0..lu.dimension() {
                product += lower[(row, k)] * upper[(k, col)];
            }
            // Used only where the short dyadic products and partial sums are exact.
            assert_eq!(product, source[(source_row, col)], "P*A[{row},{col}]");
        }
    }
}

#[test]
fn factors_match_independent_analytical_references_and_reconstruct_permuted_inputs() {
    for case in reference::CASES {
        if case.accuracy_class == "rounded_zero" {
            continue;
        }
        let source = matrix(case.n, case.n, case.a);
        let general: Lu<AnyPivots> = source.lu_allowing_zero_pivots().unwrap();
        assert_factors(&general, case.n, case.lower, case.upper, case.permutation);
        assert_exact_reconstruction(&source, &general);
        if case.first_computed_zero_pivot.is_none() {
            let strict: Lu<NonZeroPivots> = source.lu_using(NonZeroPivots).unwrap();
            assert_factors(&strict, case.n, case.lower, case.upper, case.permutation);
            assert_exact_reconstruction(&source, &strict);
            let converted: Lu<NonZeroPivots> = general.into_nonzero_pivots().unwrap();
            assert_factors(&converted, case.n, case.lower, case.upper, case.permutation);
        }
        assert_preserved(&source, case.n, case.n, case.a);
    }
}

#[test]
fn zero_pivot_errors_identify_the_first_computed_zero_and_preserve_general_factors() {
    for case in reference::CASES {
        let Some(expected_index) = case.first_computed_zero_pivot else {
            continue;
        };
        let source = matrix(case.n, case.n, case.a);
        let error = source.lu_using(NonZeroPivots).unwrap_err();
        assert!(error.source().is_none());
        assert!(
            matches!(error, LuError::ZeroPivot { step } if step == expected_index),
            "{}",
            case.name
        );
        let general = source.lu_allowing_zero_pivots().unwrap();
        let lower = bits(&general.lower().unwrap());
        let upper = bits(&general.upper().unwrap());
        let permutation: Vec<_> = general.permutation().collect();
        let error = general.into_nonzero_pivots().unwrap_err();
        assert!(error.source().is_none());
        assert!(!error.to_string().is_empty());
        match &error {
            LuConversionError::ZeroPivot { index, lu } => {
                assert_eq!(*index, expected_index);
                assert_eq!(lu.dimension(), case.n);
            }
            other => panic!("unexpected conversion error: {other:?}"),
        }
        assert_eq!(bits(&error.lu().lower().unwrap()), lower);
        assert_eq!(bits(&error.lu().upper().unwrap()), upper);
        assert_eq!(error.lu().permutation().collect::<Vec<_>>(), permutation);
        let recovered = error.into_lu();
        assert_eq!(bits(&recovered.lower().unwrap()), lower);
        assert_eq!(bits(&recovered.upper().unwrap()), upper);
        assert_eq!(recovered.permutation().collect::<Vec<_>>(), permutation);
        assert_preserved(&source, case.n, case.n, case.a);
    }
}

#[test]
fn zero_column_skip_continues_with_later_swaps_and_elimination() {
    let values = [-0.0, 1.0, 1.0, -0.0, 1.0, 2.0, 0.0, 2.0, 1.0];
    let source = matrix(3, 3, &values);
    let lu = source.lu_allowing_zero_pivots().unwrap();
    assert_factors(
        &lu,
        3,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0],
        &[-0.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 1.5],
        &[0, 2, 1],
    );
    let lower = lu.lower().unwrap();
    assert_eq!(lu.upper().unwrap()[(0, 0)].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(lower[(1, 0)].to_bits(), 0);
    assert_eq!(lower[(2, 0)].to_bits(), 0);
    assert_exact_reconstruction(&source, &lu);
    assert_preserved(&source, 3, 3, &values);
}

#[test]
fn signed_zero_pivots_are_rejected_and_stored_factor_values_are_preserved() {
    let source = matrix(2, 2, &[1.0, 0.0, -0.0, 1.0]);
    let strict = source.lu_using(NonZeroPivots).unwrap();
    // A nonzero pivot uses ordinary division; only skipped multipliers normalize zero.
    assert_eq!(
        strict.lower().unwrap()[(1, 0)].to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_preserved(&source, 2, 2, &[1.0, 0.0, -0.0, 1.0]);
    for zero in [0.0_f64, -0.0] {
        let values = [1.0, -0.0, 0.0, 0.0, zero, -0.0, 0.0, zero, zero];
        let source = matrix(3, 3, &values);
        assert!(matches!(
            source.lu_using(NonZeroPivots),
            Err(LuError::ZeroPivot { step: 1 })
        ));
        let lu = source.lu_allowing_zero_pivots().unwrap();
        assert_eq!(lu.upper().unwrap()[(0, 1)].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(lu.lower().unwrap()[(2, 1)].to_bits(), 0);
        assert!(matches!(
            lu.into_nonzero_pivots(),
            Err(LuConversionError::ZeroPivot { index: 1, .. })
        ));
        let scalar = matrix(1, 1, &[zero]);
        assert!(matches!(
            scalar.lu_using(NonZeroPivots),
            Err(LuError::ZeroPivot { step: 0 })
        ));
        let general = scalar.lu_allowing_zero_pivots().unwrap();
        assert_eq!(general.upper().unwrap()[(0, 0)].to_bits(), zero.to_bits());
        assert_preserved(&source, 3, 3, &values);
    }
}

#[test]
fn finite_nonzero_pivots_have_no_small_magnitude_cutoff() {
    for pivot in [f64::from_bits(1), f64::MIN_POSITIVE, 2.0_f64.powi(-500)] {
        for pivot in [pivot, -pivot] {
            let source = matrix(2, 2, &[pivot, 0.0, 0.0, pivot]);
            let strict = source.lu_using(NonZeroPivots).unwrap();
            assert_factors(
                &strict,
                2,
                &[1.0, 0.0, 0.0, 1.0],
                &[pivot, 0.0, 0.0, pivot],
                &[0, 1],
            );
            let converted = source
                .lu_allowing_zero_pivots()
                .unwrap()
                .into_nonzero_pivots()
                .unwrap();
            assert_eq!(
                bits(&converted.upper().unwrap()),
                bits(&strict.upper().unwrap())
            );
        }
    }
}

#[test]
fn finite_underflow_in_division_and_update_products_is_permitted() {
    let tiny = f64::from_bits(1);
    // tiny / 2 and tiny * 1/2 round to zero; neither is a non-finite result.
    for (values, expected_lower, expected_upper) in [
        (
            [2.0, 0.0, tiny, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [2.0, 0.0, 0.0, 1.0],
        ),
        (
            [1.0, tiny, 0.5, tiny],
            [1.0, 0.0, 0.5, 1.0],
            [1.0, tiny, 0.0, tiny],
        ),
    ] {
        let source = matrix(2, 2, &values);
        assert_factors(
            &source.lu_using(NonZeroPivots).unwrap(),
            2,
            &expected_lower,
            &expected_upper,
            &[0, 1],
        );
        assert_factors(
            &source.lu_allowing_zero_pivots().unwrap(),
            2,
            &expected_lower,
            &expected_upper,
            &[0, 1],
        );
        assert_preserved(&source, 2, 2, &values);
    }
}

#[test]
fn tiny_pivots_use_direct_division_and_updates_do_not_fuse() {
    let tiny = f64::from_bits(1);
    // Direct tiny/tiny is one; forming a reciprocal first would overflow.
    let source = matrix(2, 2, &[tiny, 1.0, tiny, 2.0]);
    assert_factors(
        &source.lu_using(NonZeroPivots).unwrap(),
        2,
        &[1.0, 0.0, 1.0, 1.0],
        &[tiny, 1.0, 0.0, 1.0],
        &[0, 1],
    );

    // (1-e)*(1+e) rounds to one before subtraction. A fused update
    // would retain e^2 and incorrectly make the strict construction succeed.
    let e = 2.0_f64.powi(-52);
    let values = [1.0, 1.0 + e, 1.0 - e, 1.0];
    let source = matrix(2, 2, &values);
    assert!(matches!(
        source.lu_using(NonZeroPivots),
        Err(LuError::ZeroPivot { step: 1 })
    ));
    let general = source.lu_allowing_zero_pivots().unwrap();
    assert_eq!(general.upper().unwrap()[(1, 1)], 0.0);
    assert!(matches!(
        general.into_nonzero_pivots(),
        Err(LuConversionError::ZeroPivot { index: 1, .. })
    ));
    assert_preserved(&source, 2, 2, &values);
}

#[test]
fn empty_factors_satisfy_both_states_and_conversion() {
    let source = matrix(0, 0, &[]);
    let strict: Lu<NonZeroPivots> = source.lu_using(NonZeroPivots).unwrap();
    let general: Lu<AnyPivots> = source.lu_allowing_zero_pivots().unwrap();
    assert_factors(&strict, 0, &[], &[], &[]);
    assert_factors(&general, 0, &[], &[], &[]);
    assert_factors(&general.into_nonzero_pivots().unwrap(), 0, &[], &[], &[]);
}

#[test]
fn factors_outlive_the_source_and_extracted_matrices_have_independent_ownership() {
    let (strict, general) = {
        let mut source = matrix(2, 2, &[4.0, 1.0, 1.0, 3.0]);
        let strict = source.lu_using(NonZeroPivots).unwrap();
        let general = source.lu_allowing_zero_pivots().unwrap();
        source[(0, 0)] = f64::NAN;
        source[(1, 1)] = -100.0;
        (strict, general)
    };
    fn check<S>(lu: &Lu<S>) -> (Matrix, Matrix) {
        let mut lower = lu.lower().unwrap();
        let mut upper = lu.upper().unwrap();
        lower[(1, 0)] = -7.0;
        upper[(0, 0)] = -8.0;
        assert_factors(
            lu,
            2,
            &[1.0, 0.0, 0.25, 1.0],
            &[4.0, 1.0, 0.0, 2.75],
            &[0, 1],
        );
        (lower, upper)
    }
    let (lower, upper) = check(&strict);
    check(&general);
    drop(strict);
    drop(general);
    assert_eq!(lower[(1, 0)], -7.0);
    assert_eq!(upper[(0, 0)], -8.0);
}

#[test]
fn square_shape_validation_precedes_finite_scans_and_extreme_empty_dimensions() {
    for (rows, cols) in [
        (1, 2),
        (2, 1),
        (0, 3),
        (3, 0),
        (0, usize::MAX),
        (usize::MAX, 0),
    ] {
        let values = vec![f64::NAN; rows * cols];
        let source = matrix(rows, cols, &values);
        for error in [
            source.lu_using(NonZeroPivots).unwrap_err(),
            source.lu_allowing_zero_pivots().unwrap_err(),
        ] {
            assert!(error.source().is_none());
            assert!(!error.to_string().is_empty());
            assert!(
                matches!(error, LuError::NotSquare { rows: r, cols: c } if (r, c) == (rows, cols))
            );
        }
        assert_preserved(&source, rows, cols, &values);
    }
}

#[test]
fn finite_scans_reject_the_first_row_major_invalid_value_before_arithmetic() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for first in 0..9 {
            // This leading block would overflow in elimination if input validation were delayed.
            let mut values = [1.0, f64::MAX, 0.0, 1.0, -f64::MAX, 0.0, 0.0, 0.0, 1.0];
            values[first] = invalid;
            if first + 1 < values.len() {
                values[first + 1] = f64::NAN;
            }
            let source = matrix(3, 3, &values);
            for error in [
                source.lu_using(NonZeroPivots).unwrap_err(),
                source.lu_allowing_zero_pivots().unwrap_err(),
            ] {
                assert!(error.source().is_none());
                match error {
                    LuError::NonFiniteInput { row, col, value } => {
                        assert_eq!((row, col), (first / 3, first % 3));
                        if invalid.is_nan() {
                            assert!(value.is_nan());
                        } else {
                            assert_eq!(value, invalid);
                        }
                    }
                    other => panic!("unexpected error: {other:?}"),
                }
            }
            assert_preserved(&source, 3, 3, &values);
        }
    }
}

#[test]
fn arithmetic_failures_report_the_first_working_coordinate_and_step() {
    let max = f64::MAX;
    for (n, values, expected_step, expected_row, expected_col, expected_value) in [
        (2, vec![1.0, max, 1.0, -max], 0, 1, 1, f64::NEG_INFINITY),
        (2, vec![1.0, -max, 2.0, max], 0, 1, 1, f64::NEG_INFINITY),
        (
            3,
            vec![1.0, max, max, 1.0, -max, -max, 1.0, -max, -max],
            0,
            1,
            1,
            f64::NEG_INFINITY,
        ),
        (
            3,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, -max, 0.0, 1.0, max],
            1,
            2,
            2,
            f64::INFINITY,
        ),
    ] {
        let source = matrix(n, n, &values);
        for error in [
            source.lu_using(NonZeroPivots).unwrap_err(),
            source.lu_allowing_zero_pivots().unwrap_err(),
        ] {
            assert!(error.source().is_none());
            match error {
                LuError::NonFiniteComputation {
                    step,
                    row,
                    col,
                    stage,
                    value,
                } => {
                    assert_eq!(
                        (step, row, col),
                        (expected_step, expected_row, expected_col)
                    );
                    assert!(matches!(stage, LuStage::UpdateSubtraction));
                    assert_eq!(value, expected_value);
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }
        assert_preserved(&source, n, n, &values);
    }
}

#[test]
fn bounded_row_permutations_and_power_of_two_scaling_preserve_analytical_factors() {
    let case = reference::CASES
        .iter()
        .find(|case| case.name == "two_unique_row_swaps")
        .unwrap();
    // All six row orders have uniquely largest pivots. These scales keep every
    // nonzero product and sum normal and exact, so zero error is appropriate.
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for scale in [2.0_f64.powi(-16), -1.0, 1.0, 2.0_f64.powi(16)] {
            let values: Vec<_> = order
                .iter()
                .flat_map(|&row| {
                    case.a[row * 3..row * 3 + 3]
                        .iter()
                        .map(move |value| value * scale)
                })
                .collect();
            let upper: Vec<_> = case.upper.iter().map(|value| value * scale).collect();
            let permutation: Vec<_> = case
                .permutation
                .iter()
                .map(|expected| order.iter().position(|row| row == expected).unwrap())
                .collect();
            let source = matrix(3, 3, &values);
            let lu = source.lu_using(NonZeroPivots).unwrap();
            assert_factors(&lu, 3, case.lower, &upper, &permutation);
            assert_exact_reconstruction(&source, &lu);
            assert_preserved(&source, 3, 3, &values);
        }
    }
}

#[test]
fn allocation_errors_expose_the_typed_source_without_requiring_large_allocations() {
    let error = LuError::Allocation {
        source: AllocationError::BufferTooLarge {
            element_count: usize::MAX,
            element_size: size_of::<f64>(),
        },
    };
    assert!(!error.to_string().is_empty());
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<AllocationError>()
        .unwrap();
    assert!(
        matches!(source, AllocationError::BufferTooLarge { element_count: usize::MAX, element_size } if *element_size == size_of::<f64>())
    );
    assert!(source.source().is_none());
}

#[test]
fn public_pivot_markers_support_copy_clone_and_debug() {
    fn requires_traits<T: Copy + Clone + std::fmt::Debug>() {}
    requires_traits::<AnyPivots>();
    requires_traits::<NonZeroPivots>();
}

#[test]
fn default_lu_accepts_zero_pivots() {
    let source = Matrix::from_vec(1, 1, vec![0.0]).unwrap();
    let lu = source
        .lu()
        .expect("default factorization permits zero pivots");
    assert_eq!(lu.upper().unwrap()[(0, 0)], 0.0);
}

#[test]
fn explicit_policies_match_default_and_preserve_strict_rejection() {
    for value in [0.0, -0.0, 2.0] {
        let source = Matrix::from_vec(1, 1, vec![value]).unwrap();
        let default: Lu = source.lu().unwrap();
        let general: Lu<AnyPivots> = source.lu_using(AnyPivots).unwrap();
        assert_eq!(
            bits(&default.upper().unwrap()),
            bits(&general.upper().unwrap())
        );
        assert_eq!(
            bits(&default.lower().unwrap()),
            bits(&general.lower().unwrap())
        );
        let strict = source.lu_using(NonZeroPivots);
        assert_eq!(strict.is_ok(), value != 0.0);
        if let Err(error) = strict {
            assert!(matches!(error, LuError::ZeroPivot { step: 0 }));
        }
    }
}
