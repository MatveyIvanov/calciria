/// Requires a finite, nonnegative error less than or equal to a finite,
/// nonnegative limit. Either sign of zero counts as zero.
///
/// The caller chooses the metric and limit for the operation. For scalar
/// absolute error, pass `(actual - reference).abs()`. If the subtraction
/// overflows, the resulting infinity fails even at the largest finite limit.
#[track_caller]
pub fn assert_error_within(error: f64, limit: f64) {
    assert!(
        error.is_finite() && error >= 0.0,
        "error must be finite and nonnegative, got {error}"
    );
    assert!(
        limit.is_finite() && limit >= 0.0,
        "limit must be finite and nonnegative, got {limit}"
    );
    assert!(error <= limit, "error {error} exceeds limit {limit}");
}
