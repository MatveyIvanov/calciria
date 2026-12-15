//! Dense linear algebra for `f64`.
//!
//! Requires the `linalg` feature. Numerical operations are inherent
//! methods on the owning containers:
//!
//! - [`Vector::zeros`](crate::Vector::zeros) creates a zero vector.
//! - [`Matrix::zeros`](crate::Matrix::zeros) creates a zero matrix.
//! - [`Matrix::identity`](crate::Matrix::identity) creates an identity matrix.
//! - [`Matrix::transpose`](crate::Matrix::transpose) creates an owned transpose.
//!
//! - [`Matrix::approx_eq`](crate::Matrix::approx_eq) and
//!   [`Vector::approx_eq`](crate::Vector::approx_eq) compare elements with a checked
//!   [`ComparisonTolerance`](crate::ComparisonTolerance), without allocation.
//!
//! - [`Matrix::add`](crate::Matrix::add), [`Matrix::sub`](crate::Matrix::sub), and
//!   [`Matrix::scale`](crate::Matrix::scale) create element-wise arithmetic results.
//!   [`Vector`](crate::Vector) provides the same methods for vectors.
//!
//! Numerical output buffers use fallible reservation and report failures through
//! typed errors. Transpose preserves the source and accepts all `f64` values.
