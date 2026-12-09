mod support;

#[path = "fixtures/rectangular_transpose.rs"]
mod rectangular_transpose;

use calciria::Matrix;
use support::assert_error_within;

#[test]
fn accepts_errors_on_the_inclusive_boundary() {
    assert_error_within((-0.0_f64 - 0.0).abs(), 0.0);
    assert_error_within(f64::from_bits(1), f64::from_bits(1));
    assert_error_within(0.125, 0.25);
    assert_error_within(f64::MAX, f64::MAX);
}

#[test]
#[should_panic(expected = "exceeds limit")]
fn a_zero_limit_rejects_the_smallest_positive_error() {
    assert_error_within(f64::from_bits(1), 0.0);
}

#[test]
fn rejects_nonfinite_or_negative_metrics_and_limits() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(std::panic::catch_unwind(|| assert_error_within(invalid, f64::MAX)).is_err());
        assert!(std::panic::catch_unwind(|| assert_error_within(0.0, invalid)).is_err());
    }
}

#[test]
#[should_panic(expected = "finite")]
fn opposite_extremes_overflow_the_absolute_error() {
    assert_error_within((f64::MAX - f64::MIN).abs(), f64::MAX);
}

#[test]
fn transpose_fixture_maps_every_rectangular_coordinate() {
    use rectangular_transpose::{COLS, INPUT, ROWS, TRANSPOSED};

    let input = Matrix::from_vec(ROWS, COLS, INPUT.to_vec()).unwrap();
    let expected = Matrix::from_vec(COLS, ROWS, TRANSPOSED.to_vec()).unwrap();
    for row in 0..ROWS {
        for col in 0..COLS {
            assert_eq!(input[(row, col)], expected[(col, row)], "({row}, {col})");
        }
    }
}
