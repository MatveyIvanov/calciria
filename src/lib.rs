//! Modular numerical computing for Rust.
//!
//! Calciria is at the library-scaffold stage. Generic owning containers and
//! `f64` dense linear algebra are the first implementation milestone.
//!
//! # Features
//!
//! No features are enabled by default. The `linalg` feature enables the
//! linear-algebra module.
//!
//! The [design manual](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/overview.md)
//! defines the planned scope, architecture, and numerical contracts.

#![forbid(unsafe_code)]

#[cfg(feature = "linalg")]
pub mod linalg;
