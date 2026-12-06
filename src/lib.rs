//! Modular numerical computing for Rust.
//!
//! Use [`Vector`] to own and access a fixed number of elements of any type.
//!
//! # Features
//!
//! [`Vector`] and its access errors are available in every build. The optional
//! `linalg` feature enables the linear-algebra module.
//!
//! The [design manual](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/overview.md)
//! defines the planned scope, architecture, and numerical contracts.

#![forbid(unsafe_code)]

pub mod error;
mod vector;

pub use vector::Vector;

#[cfg(feature = "linalg")]
pub mod linalg;
