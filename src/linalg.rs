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
//! - [`Vector::dot`](crate::Vector::dot) computes a compensated dot product.
//! - [`Vector::norm_l2`](crate::Vector::norm_l2) computes a scaled Euclidean norm.
//!   Both reductions preserve their inputs and allocate no storage.
//!   [`Vector::dot_using`](crate::Vector::dot_using) selects a
//!   [`DotAccumulation`](crate::DotAccumulation), and
//!   [`Vector::norm_l2_using`](crate::Vector::norm_l2_using) selects a
//!   [`NormAlgorithm`](crate::NormAlgorithm).
//!
//! Numerical output buffers use fallible reservation and report failures through
//! typed errors. Transpose preserves the source and accepts all `f64` values.
//!
//! - [`Matrix::matmul`](crate::Matrix::matmul) computes a matrix product.
//! - [`Matrix::matvec`](crate::Matrix::matvec) computes a matrix-vector product.
//!   Both return new owned results and default to compensated accumulation.
//!   Their `_using` variants select a [`DotAccumulation`](crate::DotAccumulation).
//!
//! # Specified v0.1 LU and solve API
//!
//! LU factorization, solves, and residual checking are specified but are not
//! implemented yet. The [versioned contract](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/lu-solve.md)
//! defines owned pivot states, the `P * A = L * U` convention, strict and general
//! construction, and shared one-shot and reusable solve behavior.
//!
//! Typed `solve_using` policies distinguish a plain solution vector from an
//! immutable result that passed an explicit componentwise residual check.
//! Checking through stored factors requires a supplied reference matrix.
//! Independent candidate checking also accepts rectangular systems and
//! preserves the candidate in verification errors. See the
//! [reference and verification contract](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/lu-verification.md)
//! for numerical measures and planned behavior coverage.
