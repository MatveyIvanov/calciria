//! Dense linear algebra for `f64`.
//!
//! Requires the `linalg` feature. Initialization and transpose are inherent
//! methods on the owning containers:
//!
//! - [`Vector::zeros`](crate::Vector::zeros) creates a zero vector.
//! - [`Matrix::zeros`](crate::Matrix::zeros) creates a zero matrix.
//! - [`Matrix::identity`](crate::Matrix::identity) creates an identity matrix.
//! - [`Matrix::transpose`](crate::Matrix::transpose) creates an owned transpose.
//!
//! Numerical output buffers use fallible reservation and report failures through
//! typed errors. Transpose preserves the source and accepts all `f64` values.
