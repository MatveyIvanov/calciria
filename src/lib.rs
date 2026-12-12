//! Modular numerical computing for Rust.
//!
//! Use [`Matrix`] and [`Vector`] to own and access elements of any type.
//!
//! # Features
//!
//! [`Matrix`], [`Vector`], and their structural errors are available in every
//! build. The optional `linalg` feature enables `f64` zero and identity
//! initialization, owned transpose, and the linear-algebra module.
//!
//! The [design manual](https://github.com/MatveyIvanov/calciria/blob/main/docs/src/overview.md)
//! defines the planned scope, architecture, and numerical contracts.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(feature = "linalg"),
    doc = r"
Without `linalg`, numerical initializers and transpose are unavailable.
Enable the feature to use the examples in the linear-algebra API reference.

```compile_fail,E0599
use calciria::Vector;
let vector = Vector::<f64>::zeros(3);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::<f64>::zeros(2, 3);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::<f64>::identity(2);
```

```compile_fail,E0599
use calciria::Matrix;
let matrix = Matrix::from_vec(1, 2, vec![3.0_f64, 7.0]).unwrap();
let output = matrix.transpose();
```
"
)]

#[cfg(feature = "linalg")]
mod buffer;

pub mod error;
mod matrix;
mod vector;

pub use matrix::Matrix;
pub use vector::Vector;

#[cfg(feature = "linalg")]
pub mod linalg;
