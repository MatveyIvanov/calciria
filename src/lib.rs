//! Modular numerical computing for Rust.
//!
//! Use [`Matrix`] and [`Vector`] to own and access elements of any type.
//!
//! # Features
//!
//! [`Matrix`], [`Vector`], and their structural errors are available in every
//! build. The optional `linalg` feature enables the linear-algebra module.
//!
//! The [design manual](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/overview.md)
//! defines the planned scope, architecture, and numerical contracts.

#![forbid(unsafe_code)]

pub mod error;
mod matrix;
mod vector;

pub use matrix::Matrix;
pub use vector::Vector;

#[cfg(feature = "linalg")]
pub mod linalg;
